#!/usr/bin/env python3
"""Wave 14B/14C 5-State Competitor AF3 Counter-Screen Generator & Evaluator.

Builds and validates AlphaFold 3 v1 JSON payloads for the full Wave 14C Quadrivalent AND-Gate
panel across BOTH `N624` intra-site glycoform specificity AND `N624` vs `N523` site specificity:

  - Positive State: `pos_n624_a3g3f`   (`Sushi 4-5 8x SER [549..726]` + 12-sugar `A3G3F` @ `N51/N624`)
  - Competitor 1:   `n624_a3g0f`       (`Sushi 4-5 8x SER` + 9-sugar `A3G0F`, 0 Gal)
  - Competitor 2:   `n624_a3g1f`       (`Sushi 4-5 8x SER` + 10-sugar `A3G1F`, `Gal-L` only)
  - Competitor 3:   `n624_a4g2f_iso1`  (`Sushi 4-5 8x SER` + 12-sugar `A4G2F-Iso1`: `Gal-L + Gal-M` + b1,6-GlcNAc on `H:O6`)
  - Competitor 4:   `n624_a4g2f_iso2`  (`Sushi 4-5 8x SER` + 12-sugar `A4G2F-Iso2`: `Gal-L + Gal-N` + b1,6-GlcNAc on `H:O6`)
  - Competitor 5:   `n523_ctld_a3g3f`  (`CTLD 410..548 3x SER [Y424S,V438S,M442S]` + 12-sugar `A3G3F` @ `N89/N523`)

Both target domains (`549..726 8x SER` and `410..548 3x SER`) hard-enforce
`structure.assert_target_cut_scar_clean` with `msa_checked == True` and `>= 100` homolog rows
(aborting immediately on missing or 1-row dummy MSAs).

Scoring enforces **per-Gal-chain (`Gal-L`, `Gal-M`, `Gal-N`) `pair_iptm` + 3D `n_gals_engaged_c45`
+ `core_fuc_c45 == 0`**, dynamically resolved from AF3 `bondedAtomPairs` / CIF `_struct_conn` + `resname`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else SCRIPTS_DIR
BUNDLED_HALL_DIR = SCRIPTS_DIR / "hallucination"
HALL_DIR = (
    BUNDLED_HALL_DIR
    if (BUNDLED_HALL_DIR / "af3_hall").is_dir()
    else (REPO_ROOT / "scripts" / "hallucination")
)
for _p in (str(BUNDLED_HALL_DIR), str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, structure  # noqa: E402
from af3_hall.predictor import SugarNode  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

# ---------------------------------------------------------------------------
# Competitor Glycoform Trees & N523 Cut-Scar-Mitigated CTLD Constants
# ---------------------------------------------------------------------------
_A3G0F_NODES = predictor.GLYCOFORM_TREES["A3G0F"]
_A3G3F_NODES = predictor.GLYCOFORM_TREES["A3G3F"]

# A3G1F (L only): 10 sugars = A3G0F (9) + GAL(R10) on R6(O4)
_A3G1F_NODES: tuple[SugarNode, ...] = _A3G0F_NODES + (
    SugarNode("R10", "GAL", "R6", "O4", "C1"),
)

# A4G2F-Iso1 (L + M + b1,6-GlcNAc on H:O6): 12 sugars
_A4G2F_ISO1_NODES: tuple[SugarNode, ...] = _A3G0F_NODES + (
    SugarNode("R9", "NAG", "R5", "O6", "C1"),
    SugarNode("R10", "GAL", "R6", "O4", "C1"),
    SugarNode("R11", "GAL", "R7", "O4", "C1"),
)

# A4G2F-Iso2 (L + N + b1,6-GlcNAc on H:O6): 12 sugars
_A4G2F_ISO2_NODES: tuple[SugarNode, ...] = _A3G0F_NODES + (
    SugarNode("R9", "NAG", "R5", "O6", "C1"),
    SugarNode("R10", "GAL", "R6", "O4", "C1"),
    SugarNode("R12", "GAL", "R8", "O4", "C1"),
)

WAVE14B_GLYCOFORM_TREES: dict[str, tuple[SugarNode, ...]] = {
    "A3G3F": _A3G3F_NODES,
    "A3G0F": _A3G0F_NODES,
    "A3G1F": _A3G1F_NODES,
    "A4G2F_ISO1": _A4G2F_ISO1_NODES,
    "A4G2F_ISO2": _A4G2F_ISO2_NODES,
}

# Cut-scar-clean N523 (mature N498) CTLD domain: residues 410..548 (139 aa, 3/3 disulfides:
# C411-C422, C439-C539, C513-C531) with 3x SER mitigation at N-terminal scar (Y424S, V438S, M442S)
N523_CTLD_CROP_RANGE: tuple[int, int] = (410, 548)
N523_LOCAL_POS_1BASED: int = 498 - 410 + 1  # 89 (NLT sequon at 89..91)
N523_CTLD_3SER_SPECS: tuple[tuple[int, int, str, str], ...] = (
    (15, 424, "Y", "S"),
    (29, 438, "V", "S"),
    (33, 442, "M", "S"),
)
MIN_N523_MSA_HOMOLOGS: int = 100
DEFAULT_WORK_FULL_BARE_JSON = Path(
    "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json"
)
DEFAULT_N523_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "ctld_410_548_3ser_unpaired_msa.json"
DEFAULT_COUNTERSCREEN_OUT_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave14c_5state_counterscreen"

COUNTERSCREEN_STATES: tuple[str, ...] = (
    "pos_n624_a3g3f",
    "n624_a3g0f",
    "n624_a3g1f",
    "n624_a4g2f_iso1",
    "n624_a4g2f_iso2",
    "n523_ctld_a3g3f",
)

SELECTIVITY_GATES: dict[str, float] = {
    "pos_gly_iptm_min": 0.55,
    "pos_per_gal_iptm_min": 0.45,
    "intra_site_delta_min": 0.15,
    "site_n624_over_n523_delta_min": 0.15,
    "max_competitor_gly_iptm": 0.45,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_verified_n523_ctld_3ser_target(
    *,
    full_bare_cif: Path | None = None,
    n523_msa_json: Path | None = DEFAULT_N523_MSA_JSON,
    full_bare_json: Path | None = DEFAULT_WORK_FULL_BARE_JSON,
    min_homologs: int = MIN_N523_MSA_HOMOLOGS,
) -> dict[str, Any]:
    """Build cut-scar-clean `CTLD 410..548 3x SER` target for `N523-A3G3F` and enforce >=100-row MSA."""
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_cx = structure.load_structure(fb_cif, target_chain="A", binder_chain="A")
    fb_ch = fb_cx.all_chains.get("A", fb_cx.target)
    lo, hi = N523_CTLD_CROP_RANGE
    wt_chars = [
        structure._CUT_SCAR_AA3_TO_1.get(fb_ch.resnames[i].upper(), "X")
        for i, r in enumerate(fb_ch.resids)
        if lo <= int(r) <= hi
    ]
    if len(wt_chars) != (hi - lo + 1):
        raise ValueError(
            f"Expected {hi - lo + 1} residues in {lo}..{hi} from {fb_cif}, got {len(wt_chars)}"
        )

    mut_chars = list(wt_chars)
    mask_idx0: list[int] = []
    for pos1, mat_rid, exp_wt, new_aa in N523_CTLD_3SER_SPECS:
        if mut_chars[pos1 - 1] != exp_wt:
            raise ValueError(
                f"Expected {exp_wt} at resid {mat_rid} (pos {pos1}), got {mut_chars[pos1 - 1]}"
            )
        mut_chars[pos1 - 1] = new_aa
        mask_idx0.append(pos1 - 1)
    t_seq = "".join(mut_chars)

    msa_payload: dict[str, Any] | None = None
    unpaired = ""
    if n523_msa_json is not None and n523_msa_json.exists():
        msa_payload = json.loads(n523_msa_json.read_text(encoding="utf-8"))
        unpaired, _, _ = predictor.extract_msa_fields(msa_payload, t_seq)
    elif full_bare_json is not None and full_bare_json.exists():
        fb_data = json.loads(full_bare_json.read_text(encoding="utf-8"))
        prot = fb_data["sequences"][0]["protein"] if "sequences" in fb_data else fb_data
        raw_unp = str(prot.get("unpairedMsa") or "")
        if raw_unp.strip():
            cropped = predictor.crop_a3m(raw_unp, lo - 1, hi)
            unpaired = w14b._mask_a3m_positions(cropped, t_seq, mask_idx0)
            msa_payload = {
                "name": "ctld_410_548_3ser_a3m",
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": t_seq,
                            "unpairedMsa": unpaired,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            }

    if msa_payload is None or not unpaired.strip():
        raise FileNotFoundError(
            f"N523 CTLD 3xSER real MSA missing (checked n523_msa_json={n523_msa_json} and "
            f"full_bare_json={full_bare_json}); 1-row dummy MSAs are strictly forbidden."
        )

    n_hom = w14b._count_a3m_homologs(unpaired)
    if n_hom < int(min_homologs):
        raise ValueError(
            f"N523 CTLD 3xSER MSA has only {n_hom} homolog rows (< {min_homologs}); aborting."
        )

    audit = structure.assert_target_cut_scar_clean(
        target_seq=t_seq,
        full_bare_cif=fb_cif,
        crop_range=N523_CTLD_CROP_RANGE,
        target_msa_json=msa_payload,
        glycan_site_residue=N523_LOCAL_POS_1BASED,
        glycoform="A3G3F",
    )
    if not audit.get("msa_checked"):
        raise ValueError(f"N523 CTLD 3xSER target failed msa_checked: {audit}")

    return {
        "target_seq": t_seq,
        "crop_range": list(N523_CTLD_CROP_RANGE),
        "n624_local_1based": N523_LOCAL_POS_1BASED,
        "msa_fields": (unpaired, "", []),
        "n_homolog_rows": n_hom,
        "cut_scar_audit": audit,
        "full_bare_cif": str(fb_cif),
    }


def build_counterscreen_state_af3_json(
    *,
    name: str,
    target_info: Mapping[str, Any],
    binder_chains: Sequence[Mapping[str, Any]],
    glycoform_key: str,
    n_ca2_ions: int = 0,
    seed: int = 101,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for any Wave 14B/14C glycoform (`A3G3F`, `A3G0F`, `A3G1F`, `A4G2F_ISO1`, `A4G2F_ISO2`)."""
    if glycoform_key not in WAVE14B_GLYCOFORM_TREES:
        raise ValueError(
            f"Unsupported glycoform_key={glycoform_key!r}; allowed={sorted(WAVE14B_GLYCOFORM_TREES)}"
        )

    nodes = WAVE14B_GLYCOFORM_TREES[glycoform_key]
    sequences: list[dict[str, Any]] = []
    bonded_pairs: list[list[list[Any]]] = []
    used_chains: set[str] = set()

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

    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
        "bondedAtomPairs": bonded_pairs,
    }


def build_5state_counterscreen_panel_for_candidate(
    cand: Mapping[str, Any],
    *,
    n624_target_info: Mapping[str, Any],
    n523_target_info: Mapping[str, Any],
    seed: int = 101,
) -> dict[str, dict[str, Any]]:
    """Build all 6 AF3 payloads (`pos_n624_a3g3f` + 5 competitor states) for one candidate."""
    cid = str(cand["cand_id"])
    b_chains = cand["binder_chains"]
    n_ca = int(cand.get("n_ca2_ions", 0))
    state_specs: list[tuple[str, Mapping[str, Any], str]] = [
        ("pos_n624_a3g3f", n624_target_info, "A3G3F"),
        ("n624_a3g0f", n624_target_info, "A3G0F"),
        ("n624_a3g1f", n624_target_info, "A3G1F"),
        ("n624_a4g2f_iso1", n624_target_info, "A4G2F_ISO1"),
        ("n624_a4g2f_iso2", n624_target_info, "A4G2F_ISO2"),
        ("n523_ctld_a3g3f", n523_target_info, "A3G3F"),
    ]
    return {
        st_name: build_counterscreen_state_af3_json(
            name=f"{cid}_{st_name}",
            target_info=tgt_info,
            binder_chains=b_chains,
            glycoform_key=gf_key,
            n_ca2_ions=n_ca,
            seed=seed,
        )
        for st_name, tgt_info, gf_key in state_specs
    }


def infer_af3_chain_order(
    *,
    confidences: Mapping[str, Any] | None = None,
    cx: structure.ComplexCoords | None = None,
    af3_json: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return exact ordered chain IDs indexing AF3 `chain_pair_iptm` (`token_chain_ids` preferred)."""
    if confidences and isinstance(confidences.get("token_chain_ids"), list):
        seen: list[str] = []
        seen_set: set[str] = set()
        for c in confidences["token_chain_ids"]:
            cs = str(c)
            if cs not in seen_set:
                seen.append(cs)
                seen_set.add(cs)
        if seen:
            return seen
    if cx is not None and cx.all_chains:
        return list(cx.all_chains.keys())
    if af3_json and isinstance(af3_json.get("sequences"), list):
        cids: list[str] = []
        for entry in af3_json["sequences"]:
            if not isinstance(entry, Mapping):
                continue
            val = next(iter(entry.values()))
            raw_id = val.get("id")
            if isinstance(raw_id, list):
                cids.extend(str(x) for x in raw_id)
            elif raw_id is not None:
                cids.append(str(raw_id))
        return cids
    return []


def extract_pair_iptm_from_summary(
    summary: Mapping[str, Any],
    *,
    chain_order: Sequence[str] | None = None,
    binder_chains: Sequence[str] = ("B",),
    target_chain: str = "A",
    gal_arm_chains: Mapping[str, str | None] | None = None,
    fuc_chains: Sequence[str] = (),
    stem_chains: Sequence[str] = (),
    binder_chain_indices: Sequence[int] | None = None,
    glycan_chain_indices: Sequence[int] | None = None,
    target_chain_idx: int = 0,
) -> dict[str, Any]:
    """Compute per-Gal-arm (`L, M, N`), core-Fuc, stem, and target pair ipTMs from AF3 `chain_pair_iptm`."""
    mat = summary.get("chain_pair_iptm")
    zero_per_gal = {"L": 0.0, "M": 0.0, "N": 0.0}
    if not isinstance(mat, list) or not mat:
        return {
            "per_gal_iptm": zero_per_gal,
            "gal_iptm_mean": 0.0,
            "gal_iptm_min": 0.0,
            "gal_iptm_max": 0.0,
            "core_fuc_iptm": 0.0,
            "stem_glycan_iptm_max": 0.0,
            "binder_glycan_iptm_max": 0.0,
            "binder_glycan_iptm_mean": 0.0,
            "binder_target_iptm": 0.0,
        }

    idx_map = {str(cid): idx for idx, cid in enumerate(chain_order or ())}
    if binder_chain_indices is None:
        b_indices = [idx_map[c] for c in binder_chains if c in idx_map]
    else:
        b_indices = [int(i) for i in binder_chain_indices]

    t_idx = idx_map.get(target_chain, int(target_chain_idx))

    def _max_pair(col_indices: Sequence[int]) -> float:
        vals: list[float] = []
        for bi in b_indices:
            if bi >= len(mat):
                continue
            for gi in col_indices:
                if gi < len(mat[bi]) and mat[bi][gi] is not None:
                    vals.append(float(mat[bi][gi]))
        return float(max(vals)) if vals else 0.0

    per_gal: dict[str, float] = {}
    for arm in w14.TERMINAL_GAL_ARMS:
        gcid = gal_arm_chains.get(arm) if gal_arm_chains is not None else None
        if gcid is not None and gcid in idx_map:
            per_gal[arm] = round(_max_pair([idx_map[gcid]]), 4)
        else:
            per_gal[arm] = 0.0

    fuc_idx = [idx_map[c] for c in fuc_chains if c in idx_map]
    stem_idx = [idx_map[c] for c in stem_chains if c in idx_map]
    core_fuc_iptm = round(_max_pair(fuc_idx), 4)
    stem_iptm_max = round(_max_pair(stem_idx), 4)

    if glycan_chain_indices is not None:
        all_g_idx = [int(i) for i in glycan_chain_indices]
    else:
        gal_idx = [idx_map[c] for c in (gal_arm_chains or {}).values() if c is not None and c in idx_map]
        all_g_idx = sorted(set(gal_idx + fuc_idx + stem_idx))

    all_gly_vals: list[float] = []
    for bi in b_indices:
        if bi >= len(mat):
            continue
        for gi in all_g_idx:
            if gi < len(mat[bi]) and mat[bi][gi] is not None:
                all_gly_vals.append(float(mat[bi][gi]))

    prot_iptm = _max_pair([t_idx]) if b_indices else 0.0
    inter_trimer_vals = [
        float(mat[bi][bj])
        for bi in b_indices
        for bj in b_indices
        if bi != bj and bi < len(mat) and bj < len(mat[bi]) and mat[bi][bj] is not None
    ]
    inter_trimer_max = max(inter_trimer_vals) if inter_trimer_vals else 0.0
    gal_vals_list = [per_gal[a] for a in w14.TERMINAL_GAL_ARMS]
    present_gals = [per_gal[a] for a in w14.TERMINAL_GAL_ARMS if gal_arm_chains and gal_arm_chains.get(a) is not None]
    gal_mean = float(np.mean(present_gals)) if present_gals else 0.0
    gal_min = float(min(gal_vals_list))
    gal_max = float(max(gal_vals_list))

    return {
        "per_gal_iptm": per_gal,
        "gal_iptm_mean": round(gal_mean, 4),
        "gal_iptm_min": round(gal_min, 4),
        "gal_iptm_max": round(gal_max, 4),
        "core_fuc_iptm": core_fuc_iptm,
        "stem_glycan_iptm_max": stem_iptm_max,
        "binder_glycan_iptm_max": round(max(all_gly_vals) if all_gly_vals else 0.0, 4),
        "binder_glycan_iptm_mean": round(float(np.mean(all_gly_vals)) if all_gly_vals else 0.0, 4),
        "binder_target_iptm": round(prot_iptm, 4),
        "target_chain_pair_iptm_max": round(prot_iptm, 4),
        "inter_trimer_iptm_max": round(inter_trimer_max, 4),
    }


def score_5state_af3_result(
    struct_path: Path,
    summary_json: Path | Mapping[str, Any],
    *,
    confidences_json: Path | Mapping[str, Any] | None = None,
    af3_json: Path | Mapping[str, Any] | None = None,
    binder_chains: Sequence[str] = ("B",),
    target_chain: str = "A",
    full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Score one 5-state AF3 output combining 3D per-Gal contacts & dynamic per-Gal pair_iptm."""
    summary = (
        json.loads(Path(summary_json).read_text(encoding="utf-8"))
        if isinstance(summary_json, (str, Path))
        else dict(summary_json)
    )
    confidences = (
        json.loads(Path(confidences_json).read_text(encoding="utf-8"))
        if isinstance(confidences_json, (str, Path))
        else (dict(confidences_json) if confidences_json is not None else None)
    )
    af3_payload = (
        json.loads(Path(af3_json).read_text(encoding="utf-8"))
        if isinstance(af3_json, (str, Path))
        else (dict(af3_json) if af3_json is not None else None)
    )

    sc3d = w14b.score_wave14b_complex_structure(
        struct_path,
        binder_chains=binder_chains,
        target_chain=target_chain,
        af3_json=af3_payload,
        full_bare_map=full_bare_map,
    )
    cx = structure.load_structure(
        struct_path, target_chain=target_chain, binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    chain_order = infer_af3_chain_order(confidences=confidences, cx=cx, af3_json=af3_payload)
    roles = sc3d["glycan_role_resolution"]
    iptm_metrics = extract_pair_iptm_from_summary(
        summary,
        chain_order=chain_order,
        binder_chains=binder_chains,
        target_chain=target_chain,
        gal_arm_chains=roles["gal_arm_chains"],
        fuc_chains=roles["fuc_chains"],
        stem_chains=roles["stem_chains"],
    )
    return {**sc3d, **iptm_metrics, "chain_order": list(chain_order)}


def evaluate_5state_counterscreen(
    state_scores: Mapping[str, Mapping[str, Any]],
    *,
    pos_min: float = SELECTIVITY_GATES["pos_gly_iptm_min"],
    pos_per_gal_min: float = SELECTIVITY_GATES["pos_per_gal_iptm_min"],
    intra_delta_min: float = SELECTIVITY_GATES["intra_site_delta_min"],
    site_delta_min: float = SELECTIVITY_GATES["site_n624_over_n523_delta_min"],
    max_comp_iptm: float = SELECTIVITY_GATES["max_competitor_gly_iptm"],
) -> dict[str, Any]:
    """Evaluate 5-state selectivity via per-Gal `pair_iptm` (`L,M,N`) + 3D `n_gals_engaged_c45` + `core_fuc_c45==0`."""
    pos = state_scores.get("pos_n624_a3g3f", {})
    pos_pg = {arm: float(pos.get("per_gal_iptm", {}).get(arm, 0.0)) for arm in ("L", "M", "N")}
    pos_gal_mean = float(np.mean([pos_pg["L"], pos_pg["M"], pos_pg["N"]]))
    pos_gal_min = float(min(pos_pg["L"], pos_pg["M"], pos_pg["N"]))
    pos_n_gals_3d = int(pos.get("n_gals_engaged_c45", -1))
    pos_fuc_c45 = int(pos.get("core_fuc_c45", 0))

    pos_iptm_ok = (pos_gal_mean >= float(pos_min)) and (pos_gal_min >= float(pos_per_gal_min))
    pos_broken = int(pos.get("n_broken_glycan_bonds", 0))
    pos_3d_ok = (pos_n_gals_3d == 3) and (pos_fuc_c45 == 0) and (pos_broken == 0)
    pos_ok = bool(pos_iptm_ok and pos_3d_ok)

    def _comp_iptm(st: Mapping[str, Any]) -> float:
        pg = st.get("per_gal_iptm", {})
        pg_vals = [float(pg.get(a, 0.0)) for a in ("L", "M", "N")]
        return max(
            max(pg_vals) if pg_vals else 0.0,
            float(st.get("stem_glycan_iptm_max", 0.0)),
            float(st.get("core_fuc_iptm", 0.0)),
            float(st.get("binder_glycan_iptm_max", 0.0)),
        )

    # 1) A3G0F (0 Gal): n_gals_engaged_c45 == 0, core_fuc_c45 == 0
    s_g0 = state_scores.get("n624_a3g0f", {})
    g0_iptm = _comp_iptm(s_g0)
    g0_fuc = int(s_g0.get("core_fuc_c45", 0))
    g0_ngal = int(s_g0.get("n_gals_engaged_c45", -1))
    a3g0f_ok = (
        g0_ngal == 0
        and g0_fuc == 0
        and int(s_g0.get("n_broken_glycan_bonds", 0)) == 0
        and g0_iptm <= float(max_comp_iptm)
        and (pos_gal_mean - g0_iptm) >= float(intra_delta_min)
    )

    # 2) A3G1F (Gal-L only): n_gals_engaged_c45 <= 1, M/N absent (0.0), core_fuc_c45 == 0
    s_g1 = state_scores.get("n624_a3g1f", {})
    g1_iptm = _comp_iptm(s_g1)
    g1_fuc = int(s_g1.get("core_fuc_c45", 0))
    g1_ngal = int(s_g1.get("n_gals_engaged_c45", -1))
    g1_pg = s_g1.get("per_gal_iptm", {})
    g1_c45 = s_g1.get("gal_c45", {})
    a3g1f_ok = (
        0 <= g1_ngal <= 1
        and g1_fuc == 0
        and int(s_g1.get("n_broken_glycan_bonds", 0)) == 0
        and float(g1_pg.get("M", 0.0)) == 0.0
        and float(g1_pg.get("N", 0.0)) == 0.0
        and int(g1_c45.get("M", 0)) == 0
        and int(g1_c45.get("N", 0)) == 0
        and g1_iptm <= float(max_comp_iptm)
        and (pos_gal_mean - g1_iptm) >= float(intra_delta_min)
    )

    # 3) A4G2F-Iso1 (Gal-L + Gal-M; Pocket 3 [N] strictly empty!): n_gals_engaged_c45 <= 2, N==0, core_fuc_c45==0
    s_i1 = state_scores.get("n624_a4g2f_iso1", {})
    i1_iptm = _comp_iptm(s_i1)
    i1_fuc = int(s_i1.get("core_fuc_c45", 0))
    i1_ngal = int(s_i1.get("n_gals_engaged_c45", -1))
    i1_pg = s_i1.get("per_gal_iptm", {})
    i1_c45 = s_i1.get("gal_c45", {})
    iso1_ok = (
        0 <= i1_ngal <= 2
        and i1_fuc == 0
        and int(s_i1.get("n_broken_glycan_bonds", 0)) == 0
        and float(i1_pg.get("N", 0.0)) == 0.0
        and int(i1_c45.get("N", 0)) == 0
        and i1_iptm <= float(max_comp_iptm)
        and (pos_gal_mean - i1_iptm) >= float(intra_delta_min)
    )

    # 4) A4G2F-Iso2 (Gal-L + Gal-N; Pocket 2 [M] strictly empty!): n_gals_engaged_c45 <= 2, M==0, core_fuc_c45==0
    s_i2 = state_scores.get("n624_a4g2f_iso2", {})
    i2_iptm = _comp_iptm(s_i2)
    i2_fuc = int(s_i2.get("core_fuc_c45", 0))
    i2_ngal = int(s_i2.get("n_gals_engaged_c45", -1))
    i2_pg = s_i2.get("per_gal_iptm", {})
    i2_c45 = s_i2.get("gal_c45", {})
    iso2_ok = (
        0 <= i2_ngal <= 2
        and i2_fuc == 0
        and int(s_i2.get("n_broken_glycan_bonds", 0)) == 0
        and float(i2_pg.get("M", 0.0)) == 0.0
        and int(i2_c45.get("M", 0)) == 0
        and i2_iptm <= float(max_comp_iptm)
        and (pos_gal_mean - i2_iptm) >= float(intra_delta_min)
    )

    comp_vals = {
        "n624_a3g0f": round(g0_iptm, 4),
        "n624_a3g1f": round(g1_iptm, 4),
        "n624_a4g2f_iso1": round(i1_iptm, 4),
        "n624_a4g2f_iso2": round(i2_iptm, 4),
    }
    max_intra = max(comp_vals.values())
    delta_intra = pos_gal_mean - max_intra
    intra_ok = bool(a3g0f_ok and a3g1f_ok and iso1_ok and iso2_ok and delta_intra >= float(intra_delta_min))

    # 5) N523-A3G3F off-site counter-screen: compare identical metrics (`mean(per_gal_iptm)` vs `mean(per_gal_iptm)`)
    #    plus 3D `n_gal(N624) > n_gal(N523)` and `s4_pol_bsa(N624) > n523_prot_pol_bsa` (never `mean_pos` vs `max_n523`!)
    s_n523 = state_scores.get("n523_ctld_a3g3f", {})
    n523_pg = {arm: float(s_n523.get("per_gal_iptm", {}).get(arm, 0.0)) for arm in ("L", "M", "N")}
    n523_gal_mean = float(np.mean([n523_pg["L"], n523_pg["M"], n523_pg["N"]]))
    n523_gly_max = _comp_iptm(s_n523)
    n523_n_gals_3d = int(s_n523.get("n_gals_engaged_c45", -1))
    n523_fuc = int(s_n523.get("core_fuc_c45", 0))
    pos_s4_pol = float(pos.get("sushi4_polar_bsa_A2", 0.0))
    n523_pol = float(s_n523.get("target_polar_bsa_A2", s_n523.get("sushi4_polar_bsa_A2", 0.0)))
    n523_fb_clash = int(s_n523.get("full_bare_clash_3A", 0))
    n523_sterically_blocked = bool(n523_fb_clash > 0)

    delta_n523 = pos_gal_mean - n523_gal_mean
    delta_n523_ngal = (pos_n_gals_3d - n523_n_gals_3d) if (pos_n_gals_3d >= 0 and n523_n_gals_3d >= 0) else 0
    delta_n523_pol = pos_s4_pol - n523_pol
    ngal_n624_gt_n523 = bool(pos_n_gals_3d > n523_n_gals_3d) if n523_n_gals_3d >= 0 else False
    pol_n624_gt_n523 = bool(pos_s4_pol > n523_pol)
    ngal_non_inferior = (n523_n_gals_3d < 0) or (pos_n_gals_3d >= n523_n_gals_3d)
    pol_non_inferior = (pos_s4_pol == 0.0 and n523_pol == 0.0) or (pos_s4_pol > n523_pol)
    site_ok = bool(
        delta_n523 >= float(site_delta_min)
        and n523_fuc == 0
        and ngal_non_inferior
        and pol_non_inferior
    )
    n624_beats_n523_strict = bool(
        delta_n523 > 0.0
        and ngal_n624_gt_n523
        and pol_n624_gt_n523
        and n523_fuc == 0
    )

    core_fuc_zero_ok = all(
        int(state_scores.get(st, {}).get("core_fuc_c45", 0)) == 0 for st in COUNTERSCREEN_STATES
    )
    n_broken_by_state = {
        st: int(state_scores.get(st, {}).get("n_broken_glycan_bonds", 0))
        for st in COUNTERSCREEN_STATES
        if st in state_scores
    }
    total_broken_glycan_bonds = sum(n_broken_by_state.values())
    covalent_glycan_ok = (total_broken_glycan_bonds == 0)

    return {
        "pos_n624_per_gal_iptm": {k: round(v, 4) for k, v in pos_pg.items()},
        "pos_n624_gal_iptm_mean": round(pos_gal_mean, 4),
        "pos_n624_gal_iptm_min": round(pos_gal_min, 4),
        "pos_n624_n_gals_engaged_c45": pos_n_gals_3d,
        "competitor_gly_iptms": comp_vals,
        "max_intra_competitor_gly_iptm": round(max_intra, 4),
        "delta_intra_min": round(delta_intra, 4),
        "n523_a3g3f_per_gal_iptm": {k: round(v, 4) for k, v in n523_pg.items()},
        "n523_a3g3f_gal_iptm_mean": round(n523_gal_mean, 4),
        "n523_a3g3f_gly_iptm": round(n523_gal_mean, 4),
        "n523_a3g3f_gly_iptm_max": round(n523_gly_max, 4),
        "n523_n_gals_engaged_c45": n523_n_gals_3d,
        "n523_full_bare_clash_3A": n523_fb_clash,
        "n523_sterically_blocked_full994": n523_sterically_blocked,
        "pos_s4_polar_bsa_A2": round(pos_s4_pol, 2),
        "n523_prot_polar_bsa_A2": round(n523_pol, 2),
        "delta_n624_over_n523": round(delta_n523, 4),
        "delta_n624_over_n523_ngal": delta_n523_ngal,
        "delta_n624_over_n523_s4_pol_bsa": round(delta_n523_pol, 2),
        "n624_gt_n523_ngal": ngal_n624_gt_n523,
        "n624_gt_n523_s4_pol_bsa": pol_n624_gt_n523,
        "n624_beats_n523_strict": bool(n624_beats_n523_strict and covalent_glycan_ok),
        "n_broken_glycan_bonds_by_state": n_broken_by_state,
        "total_broken_glycan_bonds": total_broken_glycan_bonds,
        "covalent_glycan_ok": covalent_glycan_ok,
        "pos_ok": pos_ok,
        "pos_3gal_ok": pos_3d_ok,
        "a3g0f_ok": a3g0f_ok,
        "a3g1f_ok": a3g1f_ok,
        "a4g2f_iso1_ok": iso1_ok,
        "a4g2f_iso2_ok": iso2_ok,
        "core_fuc_zero_ok": core_fuc_zero_ok,
        "intra_site_selectivity_ok": intra_ok,
        "site_selectivity_n624_over_n523_ok": bool(site_ok and int(s_n523.get("n_broken_glycan_bonds", 0)) == 0),
        "all_5state_pass": bool(pos_ok and intra_ok and site_ok and core_fuc_zero_ok and covalent_glycan_ok),
    }


def generate_counterscreen_bundle(
    *,
    design_manifest_json: Path | None = None,
    out_dir: Path = DEFAULT_COUNTERSCREEN_OUT_DIR,
    full_bare_cif: Path | None = None,
    full_bare_json: Path | None = DEFAULT_WORK_FULL_BARE_JSON,
    n523_msa_json: Path | None = DEFAULT_N523_MSA_JSON,
    gal3_msa_json: Path = w14b.DEFAULT_GAL3C_MSA_JSON,
    asgpr_msa_json: Path = w14b.DEFAULT_ASGPR_MSA_JSON,
    seed: int = 101,
) -> dict[str, Any]:
    """Emit verified 6-state AF3 JSON panels (`pos + 5 competitors`) for candidates in `design_manifest_json`."""
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = load_verified_n523_ctld_3ser_target(
        full_bare_cif=full_bare_cif, n523_msa_json=n523_msa_json, full_bare_json=full_bare_json
    )

    if design_manifest_json is not None and design_manifest_json.exists():
        cands = json.loads(design_manifest_json.read_text(encoding="utf-8")).get("candidates", [])
    else:
        cands = w14b.build_track_b_candidates(
            gal3_msa_json=gal3_msa_json, asgpr_msa_json=asgpr_msa_json
        )

    af3_dir = out_dir / "af3_5state_inputs"
    af3_dir.mkdir(parents=True, exist_ok=True)
    job_rows: list[dict[str, Any]] = []
    for cand in cands:
        cid = str(cand["cand_id"])
        panel = build_5state_counterscreen_panel_for_candidate(
            cand, n624_target_info=n624_info, n523_target_info=n523_info, seed=seed
        )
        paths_map: dict[str, str] = {}
        for st_name, payload in panel.items():
            p = af3_dir / cid / f"{cid}_{st_name}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            paths_map[st_name] = str(p)
        job_rows.append({"cand_id": cid, "track": cand.get("track"), "states": paths_map})

    summary = {
        "generated_utc": _utc_now(),
        "seed": int(seed),
        "n624_cut_scar_audit": n624_info["cut_scar_audit"],
        "n624_msa_homolog_rows": n624_info["n_homolog_rows"],
        "n523_cut_scar_audit": n523_info["cut_scar_audit"],
        "n523_msa_homolog_rows": n523_info["n_homolog_rows"],
        "states": list(COUNTERSCREEN_STATES),
        "n_candidates": len(job_rows),
        "jobs": job_rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wave14b_5state_manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


COMPETITOR_5_STATES: tuple[str, ...] = (
    "n624_a3g0f",
    "n624_a3g1f",
    "n624_a4g2f_iso1",
    "n624_a4g2f_iso2",
    "n523_ctld_a3g3f",
)


def _find_af3_job_outputs(search_dirs: Sequence[Path], job_name: str) -> dict[str, Path] | None:
    jn_low = job_name.lower()
    for base in search_dirs:
        if not base.exists():
            continue
        for cand_d in (base / jn_low, base / job_name):
            found = w14b.find_af3_sample_files(cand_d)
            if found is not None:
                return found
    return None


def score_stage2_5state_candidate(
    cand: Mapping[str, Any],
    *,
    state_inputs: Mapping[str, Path],
    af3_out_dirs: Sequence[Path],
    full_bare_map: structure.FullBareStericMap | None = None,
    ctld_full_bare_map: structure.FullBareStericMap | None = None,
) -> dict[str, Any]:
    """Score all 6 states for one Stage 2 candidate and run `evaluate_5state_counterscreen`."""
    cid = str(cand["cand_id"])
    b_chains = tuple(
        str(b["chain_id"])
        for b in (cand.get("binder_chains") or [{"chain_id": "B"}])
    )
    state_scores: dict[str, dict[str, Any]] = {}
    for st_name in COUNTERSCREEN_STATES:
        in_p = state_inputs.get(st_name)
        job_name = f"{cid}_{st_name}".lower()
        found = _find_af3_job_outputs(af3_out_dirs, job_name)
        if found is None:
            state_scores[st_name] = {"status": "missing_af3_output"}
            continue
        # Sushi 4-5 states align onto Sushi 4 (549..632); N523 CTLD aligns onto full994 CTLD (410..548)!
        fb_use = ctld_full_bare_map if st_name == "n523_ctld_a3g3f" else full_bare_map
        conf_p = found.get("confidences")
        sc = score_5state_af3_result(
            found["cif"],
            found["summary"],
            confidences_json=conf_p if (conf_p is not None and conf_p.exists()) else None,
            af3_json=in_p if (in_p is not None and in_p.exists()) else None,
            binder_chains=b_chains,
            full_bare_map=fb_use,
        )
        ac = w14b.extract_af3_confidence_metrics(
            found["summary"],
            conf_p if (conf_p is not None and conf_p.exists()) else None,
            binder_chains=b_chains,
        )
        state_scores[st_name] = {
            "model_cif": str(found["cif"]),
            **ac,
            **sc,
        }

    eval_5s = evaluate_5state_counterscreen(state_scores)
    pos = state_scores.get("pos_n624_a3g3f", {})
    n523 = state_scores.get("n523_ctld_a3g3f", {})
    return {
        "cand_id": cid,
        "track": cand.get("track"),
        "architecture": cand.get("architecture"),
        "gal3_mutant": cand.get("gal3_mutant"),
        "hinge_len": cand.get("hinge_len"),
        "stalk": cand.get("stalk"),
        "binder_chains": list(b_chains),
        "pos_fb_clash_3A": pos.get("full_bare_clash_3A"),
        "pos_n_broken_glycan_bonds": pos.get("n_broken_glycan_bonds"),
        "pos_max_glycan_bond_len_A": pos.get("max_glycan_bond_len_A"),
        "pos_s4_polar_bsa_A2": pos.get("sushi4_polar_bsa_A2"),
        "pos_core_fuc_c45": pos.get("core_fuc_c45"),
        "pos_core_fuc_stem_bsa_pct": pos.get("core_fuc_stem_bsa_pct"),
        "pos_stem_all_bsa_pct": pos.get("stem_all_bsa_pct"),
        "pos_n_gals_engaged_c45": pos.get("n_gals_engaged_c45"),
        "pos_binder_plddt": pos.get("binder_plddt"),
        "pos_iptm": pos.get("iptm"),
        "pos_target_chain_pair_iptm_max": pos.get("target_chain_pair_iptm_max"),
        "pos_inter_trimer_iptm_max": pos.get("inter_trimer_iptm_max"),
        "n523_gal_iptm_mean": n523.get("gal_iptm_mean"),
        "n523_n_gals_engaged_c45": n523.get("n_gals_engaged_c45"),
        "n523_core_fuc_c45": n523.get("core_fuc_c45"),
        "n523_full_bare_clash_3A": n523.get("full_bare_clash_3A"),
        "n523_target_polar_bsa_A2": n523.get("target_polar_bsa_A2"),
        "evaluation": eval_5s,
        "states": state_scores,
    }


def _resolve_selected_candidates(
    cand_ids: Sequence[str],
    *,
    track_b_manifest: Path,
    rfd3_stage0_passed: Path | None,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    if track_b_manifest.exists():
        tb = json.loads(track_b_manifest.read_text(encoding="utf-8"))
        for c in tb.get("candidates", []):
            by_id[str(c["cand_id"])] = c
    if rfd3_stage0_passed is not None and rfd3_stage0_passed.exists():
        s0 = json.loads(rfd3_stage0_passed.read_text(encoding="utf-8"))
        for c in s0.get("passed_all", s0.get("passed", [])):
            row = dict(c)
            if "binder_chains" not in row and row.get("sequence"):
                row["binder_chains"] = [
                    {
                        "chain_id": "B",
                        "sequence": row["sequence"],
                        "unpairedMsa": row.get("unpairedMsa") or f">B\n{row['sequence']}\n",
                    }
                ]
            by_id[str(row["cand_id"])] = row
    resolved: list[dict[str, Any]] = []
    for cid in cand_ids:
        if cid not in by_id:
            raise KeyError(f"Selected candidate {cid!r} not found in {track_b_manifest} or {rfd3_stage0_passed}")
        resolved.append(by_id[cid])
    return resolved


def run_stage2_selected_counterscreen(
    *,
    cand_ids: Sequence[str],
    work_dir: Path,
    out_json: Path,
    track_b_manifest: Path = Path("<DATA_ROOT>/pd/runs/wave14c_track_b_prep/wave14b_design_manifest.json"),
    rfd3_stage0_passed: Path = Path("<DATA_ROOT>/pd/runs/wave14c_rfd3_real_designs/wave14c_stage0_passed.json"),
    staged_5state_dir: Path = Path("<DATA_ROOT>/pd/runs/wave14c_5state_counterscreen"),
    existing_af3_out_dirs: Sequence[Path] = (
        Path("<DATA_ROOT>/pd/runs/wave14c_track_b_verify/pos_out"),
        Path("<DATA_ROOT>/pd/runs/wave14c_track_b_stage1/af3_pos_out"),
        Path("<DATA_ROOT>/pd/runs/wave14c_rfd3_real_designs/af3_stage1_out"),
    ),
    full_bare_cif: Path | None = None,
    full_bare_json: Path | None = DEFAULT_WORK_FULL_BARE_JSON,
    n523_msa_json: Path | None = DEFAULT_N523_MSA_JSON,
    gpu_lock_path: Path = Path("<DATA_ROOT>/tmp/wave12_gpu.lock"),
    num_recycles: int = 5,
    num_diffusion_samples: int = 5,
    seed: int = 101,
    force: bool = False,
) -> dict[str, Any]:
    """Stage/copy 5 competitor states for selected candidates, run AF3, and evaluate 5-state selectivity."""
    cands = _resolve_selected_candidates(
        cand_ids, track_b_manifest=track_b_manifest, rfd3_stage0_passed=rfd3_stage0_passed
    )
    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    n523_info = load_verified_n523_ctld_3ser_target(
        full_bare_cif=full_bare_cif, n523_msa_json=n523_msa_json, full_bare_json=full_bare_json
    )
    fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
    fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
    ctld_fb_map = structure.load_full_bare_steric_map(
        fb_cif, s4_range=(410, 548), exclude_ranges=((410, 548),)
    )

    comp_in_dir = work_dir / "af3_comp_inputs"
    comp_out_dir = work_dir / "af3_comp_out"
    comp_in_dir.mkdir(parents=True, exist_ok=True)
    comp_out_dir.mkdir(parents=True, exist_ok=True)

    state_inputs_by_id: dict[str, dict[str, Path]] = {}
    for cand in cands:
        cid = str(cand["cand_id"])
        staged_cand_dir = staged_5state_dir / "af3_5state_inputs" / cid
        st_map: dict[str, Path] = {}
        panel_cache: dict[str, dict[str, Any]] | None = None
        for st_name in COUNTERSCREEN_STATES:
            staged_p = staged_cand_dir / f"{cid}_{st_name}.json"
            if st_name == "pos_n624_a3g3f":
                if staged_p.exists():
                    st_map[st_name] = staged_p
                elif cand.get("stage1_pos_json") and Path(str(cand["stage1_pos_json"])).exists():
                    st_map[st_name] = Path(str(cand["stage1_pos_json"]))
                else:
                    if panel_cache is None:
                        panel_cache = build_5state_counterscreen_panel_for_candidate(
                            cand, n624_target_info=n624_info, n523_target_info=n523_info, seed=seed
                        )
                    pos_p = work_dir / "pos_inputs" / f"{cid}_{st_name}.json"
                    pos_p.parent.mkdir(parents=True, exist_ok=True)
                    pos_p.write_text(json.dumps(panel_cache[st_name], indent=2) + "\n", encoding="utf-8")
                    st_map[st_name] = pos_p
                # If positive AF3 output does not exist yet, include it in comp_in_dir
                if _find_af3_job_outputs(list(existing_af3_out_dirs) + [comp_out_dir], f"{cid}_{st_name}") is None:
                    shutil.copy2(st_map[st_name], comp_in_dir / f"{cid}_{st_name}.json")
                continue

            dst_p = comp_in_dir / f"{cid}_{st_name}.json"
            if staged_p.exists():
                if not dst_p.exists() or force:
                    shutil.copy2(staged_p, dst_p)
            else:
                if panel_cache is None:
                    panel_cache = build_5state_counterscreen_panel_for_candidate(
                        cand, n624_target_info=n624_info, n523_target_info=n523_info, seed=seed
                    )
                if not dst_p.exists() or force:
                    dst_p.write_text(json.dumps(panel_cache[st_name], indent=2) + "\n", encoding="utf-8")
            st_map[st_name] = dst_p
        state_inputs_by_id[cid] = st_map

    done_flag = work_dir / ".done_stage2_5state"
    if force or not done_flag.exists():
        af3_py = Path("/opt/soft/anaconda3/envs/af3/bin/python")
        af3_dir = Path("/opt/soft/alphafold3")
        cmd = [
            str(af3_py),
            str(af3_dir / "run_alphafold.py"),
            f"--input_dir={comp_in_dir}",
            f"--output_dir={comp_out_dir}",
            f"--model_dir={af3_dir / 'models'}",
            f"--db_dir={af3_dir / 'public_databases'}",
            "--jax_compilation_cache_dir=<DATA_ROOT>/tmp/jax_cache_af3",
            "--buckets=512,768,1024,1280",
            "--run_data_pipeline=false",
            "--resolve_msa_overlaps=false",
            "--force_output_dir=true",
            f"--num_recycles={int(num_recycles)}",
            f"--num_diffusion_samples={int(num_diffusion_samples)}",
        ]
        env = dict(os.environ)
        env["TZ"] = "UTC"
        env["PATH"] = f"{af3_py.parent}:{env.get('PATH', '')}"
        env["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["TMPDIR"] = "<DATA_ROOT>/tmp"
        gpu_lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_mode = fcntl.LOCK_SH if os.environ.get("ALLOW_COEXIST_MD") == "1" else fcntl.LOCK_EX
        log_p = work_dir / "logs" / "stage2_5state_af3.log"
        log_p.parent.mkdir(parents=True, exist_ok=True)
        with gpu_lock_path.open("a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), lock_mode | fcntl.LOCK_NB)
            try:
                t0 = time.time()
                with log_p.open("w", encoding="utf-8") as log_f:
                    proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, check=False)
                if proc.returncode != 0:
                    tail = "\n".join(log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
                    raise RuntimeError(f"Stage 2 5-State AF3 failed (rc={proc.returncode}):\n{tail}")
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        done_flag.write_text(f"{_utc_now()}\twall_s={time.time() - t0:.2f}\n", encoding="utf-8")

    all_out_dirs = [comp_out_dir] + list(existing_af3_out_dirs)
    results = [
        score_stage2_5state_candidate(
            cand,
            state_inputs=state_inputs_by_id[str(cand["cand_id"])],
            af3_out_dirs=all_out_dirs,
            full_bare_map=fb_map,
            ctld_full_bare_map=ctld_fb_map,
        )
        for cand in cands
    ]
    results.sort(
        key=lambda r: (
            -int(bool(r["evaluation"].get("all_5state_pass"))),
            -float(r["evaluation"].get("delta_n624_over_n523", -9.0)),
            -float(r["evaluation"].get("delta_intra_min", -9.0)),
        )
    )
    payload = {
        "scored_utc": _utc_now(),
        "work_dir": str(work_dir),
        "n624_msa_homolog_rows": n624_info["n_homolog_rows"],
        "n523_msa_homolog_rows": n523_info["n_homolog_rows"],
        "num_recycles": int(num_recycles),
        "num_diffusion_samples": int(num_diffusion_samples),
        "n_candidates": len(results),
        "n_all_5state_pass": sum(1 for r in results if r["evaluation"].get("all_5state_pass")),
        "winner_ids": [r["cand_id"] for r in results if r["evaluation"].get("all_5state_pass")],
        "results": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


_GLYCAM_LINK_MAP: dict[tuple[str, frozenset[str]], str] = {
    ("FUC", frozenset()): "0fA",
    ("GAL", frozenset()): "0LB",
    ("BMA", frozenset({"O3", "O6"})): "VMB",
    ("BMA", frozenset()): "0MB",
    ("NAG", frozenset({"O4", "O6"})): "UYB",
    ("NAG", frozenset({"O4"})): "4YB",
    ("NAG", frozenset({"O6"})): "6YB",
    ("NAG", frozenset()): "0YB",
    ("MAN", frozenset({"O2"})): "2MA",
    ("MAN", frozenset({"O2", "O4"})): "YMA",
    ("MAN", frozenset({"O2", "O6"})): "XMA",
    ("MAN", frozenset({"O6"})): "6MA",
    ("MAN", frozenset()): "0MA",
}
_GLYCAM_NAG_RENAME: dict[str, str] = {"C7": "C2N", "O7": "O2N", "C8": "CME"}


def _fmt_pdb_atom(
    rec: str,
    serial: int,
    aname: str,
    rname: str,
    chain_id: str,
    resid: int,
    x: float,
    y: float,
    z: float,
    el: str,
) -> str:
    afmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
    return (
        f"{rec:<6s}{serial:5d} {afmt} {rname:>3s} {chain_id:1s}{resid:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n"
    )


def prepare_stage3_md_pdb(
    cif_path: Path,
    af3_json_path: Path,
    out_pdb: Path,
    *,
    binder_chains: Sequence[str] = ("B",),
    target_chain: str = "A",
) -> dict[str, Any]:
    """Convert AF3 multi-chain complex CIF (`A` + `B..` + `A3G3F`/`A4G2F-Iso1`/`A3G0F`) into GLYCAM-06j-1 PDB."""
    cx = structure.load_structure(
        cif_path, target_chain=target_chain, binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    t_ch = cx.all_chains.get(target_chain)
    if t_ch is None or t_ch.n_res == 0:
        raise ValueError(f"Target chain {target_chain!r} missing in {cif_path}")

    af3_payload = json.loads(af3_json_path.read_text(encoding="utf-8"))
    sugar_chains: dict[str, structure.ChainAtoms] = {
        cid: ch
        for cid, ch in cx.all_chains.items()
        if ch.n_res > 0 and all(rn.strip().upper() in w14b.SUGAR_RESNAMES for rn in ch.resnames)
    }

    child_ox: dict[str, set[str]] = {cid: set() for cid in sugar_chains}
    gly_edges: list[tuple[str, int, str, str, int, str]] = []
    nglyc_rid: int | None = None
    for pair in af3_payload.get("bondedAtomPairs") or []:
        if len(pair) != 2:
            continue
        p_c, p_r, p_a = str(pair[0][0]), int(pair[0][1]), str(pair[0][2]).strip().upper()
        c_c, c_r, c_a = str(pair[1][0]), int(pair[1][1]), str(pair[1][2]).strip().upper()
        if p_c == target_chain and c_c in sugar_chains:
            nglyc_rid = p_r
            gly_edges.append((p_c, p_r, p_a, c_c, int(sugar_chains[c_c].resids[0]), c_a))
        elif p_c in sugar_chains and c_c in sugar_chains:
            child_ox[p_c].add(p_a)
            gly_edges.append(
                (p_c, int(sugar_chains[p_c].resids[0]), p_a, c_c, int(sugar_chains[c_c].resids[0]), c_a)
            )

    if nglyc_rid is None and sugar_chains:
        # Fallback: first ASN ND2 closest to first NAG
        for r_idx, (rn, rid) in enumerate(zip(t_ch.resnames, t_ch.resids)):
            if rn.strip().upper() == "ASN" and "NGT" in "".join(
                w14b.AA3_TO_1.get(x.upper(), "X") for x in t_ch.resnames[r_idx : r_idx + 3]
            ):
                nglyc_rid = int(rid)
                break

    # Detect intra-chain SG-SG disulfides (< 2.5 A)
    disulfides: list[tuple[str, int, int, float]] = []
    for ch_obj in [t_ch] + [cx.all_chains[c] for c in binder_chains if c in cx.all_chains]:
        cys_sg = [
            (int(rid), pt)
            for r_idx, (rn, rid) in enumerate(zip(ch_obj.resnames, ch_obj.resids))
            if rn.strip().upper() == "CYS" and (pt := ch_obj._atom_coord(r_idx, "SG")) is not None
        ]
        for i in range(len(cys_sg)):
            for j in range(i + 1, len(cys_sg)):
                d = float(np.linalg.norm(cys_sg[i][1] - cys_sg[j][1]))
                if d <= 2.5:
                    disulfides.append((ch_obj.chain_id, cys_sg[i][0], cys_sg[j][0], round(d, 2)))

    lines: list[str] = []
    for idx_ss, (scid, r1, r2, dist_a) in enumerate(disulfides, start=1):
        lines.append(
            f"SSBOND {idx_ss:3d} CYS {scid:1s} {r1:4d}    CYS {scid:1s} {r2:4d}                          1555   1555 {dist_a:5.2f}\n"
        )

    serial = 0
    atom_serial_map: dict[tuple[str, int, str], int] = {}

    def _emit_prot(ch_obj: structure.ChainAtoms, *, nln_rid: int | None = None) -> None:
        nonlocal serial
        for r_idx, (rn, rid) in enumerate(zip(ch_obj.resnames, ch_obj.resids)):
            rn_u = rn.strip().upper()
            out_rn = "NLN" if (nln_rid is not None and int(rid) == int(nln_rid)) else rn_u
            for ai in ch_obj._res_atom_indices[r_idx]:
                an = ch_obj.atom_names[ai].strip().upper()
                el = (ch_obj.elements[ai].strip().upper() or an[0])
                if el in ("H", "D") or an.startswith("H"):
                    continue
                serial += 1
                xyz = ch_obj.xyz[ai]
                lines.append(_fmt_pdb_atom("ATOM", serial, an, out_rn, ch_obj.chain_id, int(rid), xyz[0], xyz[1], xyz[2], el))
                atom_serial_map[(ch_obj.chain_id, int(rid), an)] = serial
        lines.append("TER\n")

    _emit_prot(t_ch, nln_rid=nglyc_rid)
    for bcid in binder_chains:
        bch = cx.all_chains.get(bcid)
        if bch is None or bch.n_res == 0:
            raise ValueError(f"Binder chain {bcid!r} missing in {cif_path}")
        _emit_prot(bch, nln_rid=None)

    glycam_codes: dict[str, str] = {}
    for gcid in sorted(sugar_chains):
        gch = sugar_chains[gcid]
        ccd = gch.resnames[0].strip().upper()
        key = (ccd, frozenset(child_ox.get(gcid, set())))
        if key not in _GLYCAM_LINK_MAP:
            raise ValueError(f"Unsupported GLYCAM sugar linkage {key!r} on chain {gcid} in {cif_path}")
        gly_rn = _GLYCAM_LINK_MAP[key]
        glycam_codes[gcid] = gly_rn
        rid = int(gch.resids[0])
        for ai in gch._res_atom_indices[0]:
            raw_an = gch.atom_names[ai].strip().upper()
            el = (gch.elements[ai].strip().upper() or raw_an[0])
            if el in ("H", "D") or raw_an.startswith("H") or raw_an == "O1":
                continue
            an = _GLYCAM_NAG_RENAME.get(raw_an, raw_an) if ccd == "NAG" else raw_an
            serial += 1
            xyz = gch.xyz[ai]
            lines.append(_fmt_pdb_atom("HETATM", serial, an, gly_rn, gcid, rid, xyz[0], xyz[1], xyz[2], el))
            atom_serial_map[(gcid, rid, an)] = serial
        lines.append("TER\n")

    n_gly_bonds = 0
    glycosidic_bonds_meta: list[dict[str, Any]] = []
    for p_c, p_r, p_a, c_c, c_r, c_a in gly_edges:
        k1 = (p_c, p_r, p_a)
        k2 = (c_c, c_r, c_a)
        if k1 in atom_serial_map and k2 in atom_serial_map:
            lines.append(f"CONECT{atom_serial_map[k1]:5d}{atom_serial_map[k2]:5d}\n")
            glycosidic_bonds_meta.append(
                {
                    "parent": {"chain": p_c, "resid": p_r, "atom": p_a},
                    "child": {"chain": c_c, "resid": c_r, "atom": c_a},
                }
            )
            n_gly_bonds += 1
    disulfide_bonds_meta: list[dict[str, Any]] = []
    for scid, r1, r2, d_a in disulfides:
        k1 = (scid, r1, "SG")
        k2 = (scid, r2, "SG")
        if k1 in atom_serial_map and k2 in atom_serial_map:
            lines.append(f"CONECT{atom_serial_map[k1]:5d}{atom_serial_map[k2]:5d}\n")
            disulfide_bonds_meta.append({"chain": scid, "resid1": r1, "resid2": r2, "sg_dist_A": d_a})
    lines.append("END\n")

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(lines), encoding="utf-8")
    return {
        "pdb_path": str(out_pdb),
        "binder_chains": list(binder_chains),
        "n_heavy_atoms": serial,
        "n_glyc_asn_resid": nglyc_rid,
        "glycam_codes": glycam_codes,
        "n_glycosidic_bonds": n_gly_bonds,
        "glycosidic_bonds": glycosidic_bonds_meta,
        "n_disulfide_bonds": len(disulfide_bonds_meta),
        "disulfide_bonds": disulfide_bonds_meta,
    }


def prepare_bare_protein_md_pdb(
    struct_path: Path,
    out_pdb: Path,
    *,
    binder_chains: Sequence[str] = ("B",),
    target_chain: str = "A",
) -> dict[str, Any]:
    """Convert bare protein-protein CIF/PDB (`target_chain` + `binder_chains`, NO glycan) to heavy-atom PDB with disulfides."""
    cx = structure.load_structure(
        struct_path, target_chain=target_chain, binder_chain=binder_chains[0], glycan_chain_ids=None
    )
    t_ch = cx.all_chains.get(target_chain)
    if t_ch is None or t_ch.n_res == 0:
        raise ValueError(f"Target chain {target_chain!r} missing in {struct_path}")

    chains_to_emit: list[structure.ChainAtoms] = [t_ch]
    for bcid in binder_chains:
        bch = cx.all_chains.get(bcid)
        if bch is None or bch.n_res == 0:
            raise ValueError(f"Binder chain {bcid!r} missing in {struct_path}")
        chains_to_emit.append(bch)

    disulfides: list[tuple[str, int, int, float]] = []
    for ch_obj in chains_to_emit:
        cys_sg = [
            (int(rid), pt)
            for r_idx, (rn, rid) in enumerate(zip(ch_obj.resnames, ch_obj.resids))
            if rn.strip().upper() == "CYS" and (pt := ch_obj._atom_coord(r_idx, "SG")) is not None
        ]
        for i in range(len(cys_sg)):
            for j in range(i + 1, len(cys_sg)):
                d = float(np.linalg.norm(cys_sg[i][1] - cys_sg[j][1]))
                if d <= 2.5:
                    disulfides.append((ch_obj.chain_id, cys_sg[i][0], cys_sg[j][0], round(d, 2)))

    lines: list[str] = []
    for idx_ss, (scid, r1, r2, dist_a) in enumerate(disulfides, start=1):
        lines.append(
            f"SSBOND {idx_ss:3d} CYS {scid:1s} {r1:4d}    CYS {scid:1s} {r2:4d}                          1555   1555 {dist_a:5.2f}\n"
        )

    serial = 0
    atom_serial_map: dict[tuple[str, int, str], int] = {}
    for ch_obj in chains_to_emit:
        for r_idx, (rn, rid) in enumerate(zip(ch_obj.resnames, ch_obj.resids)):
            rn_u = rn.strip().upper()
            if rn_u == "NLN":
                rn_u = "ASN"
            for ai in ch_obj._res_atom_indices[r_idx]:
                an = ch_obj.atom_names[ai].strip().upper()
                el = (ch_obj.elements[ai].strip().upper() or an[0])
                if el in ("H", "D") or an.startswith("H"):
                    continue
                serial += 1
                xyz = ch_obj.xyz[ai]
                lines.append(_fmt_pdb_atom("ATOM", serial, an, rn_u, ch_obj.chain_id, int(rid), xyz[0], xyz[1], xyz[2], el))
                atom_serial_map[(ch_obj.chain_id, int(rid), an)] = serial
        lines.append("TER\n")

    disulfide_bonds_meta: list[dict[str, Any]] = []
    for scid, r1, r2, d_a in disulfides:
        k1 = (scid, r1, "SG")
        k2 = (scid, r2, "SG")
        if k1 in atom_serial_map and k2 in atom_serial_map:
            lines.append(f"CONECT{atom_serial_map[k1]:5d}{atom_serial_map[k2]:5d}\n")
            disulfide_bonds_meta.append({"chain": scid, "resid1": r1, "resid2": r2, "sg_dist_A": d_a})
    lines.append("END\n")

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("".join(lines), encoding="utf-8")
    return {
        "pdb_path": str(out_pdb),
        "bare_protein": True,
        "target_chain": target_chain,
        "binder_chains": list(binder_chains),
        "n_heavy_atoms": serial,
        "n_glyc_asn_resid": None,
        "glycam_codes": {},
        "n_glycosidic_bonds": 0,
        "glycosidic_bonds": [],
        "n_disulfide_bonds": len(disulfide_bonds_meta),
        "disulfide_bonds": disulfide_bonds_meta,
    }


def prep_stage3_md_bundle(
    *,
    stage2_scores_json: Path,
    out_dir: Path,
    top_k: int = 2,
    md_states: Sequence[str] = ("pos_n624_a3g3f", "n624_a4g2f_iso1", "n624_a3g0f"),
    stage2_work_dir: Path = Path("<DATA_ROOT>/pd/runs/wave14c_stage2_5state"),
    staged_5state_dir: Path = Path("<DATA_ROOT>/pd/runs/wave14c_5state_counterscreen"),
) -> dict[str, Any]:
    """Prepare Stage 3 explicit-solvent MD PDBs (A3G3F, A4G2F-Iso1, A3G0F) for top `top_k` finalists."""
    s2 = json.loads(stage2_scores_json.read_text(encoding="utf-8"))
    results = list(s2.get("results") or [])
    # Prefer Stage 2 winners; fall back to clean Stage 1 Track B winners ranked by delta_n624_over_n523
    results.sort(
        key=lambda r: (
            -int(bool(r.get("evaluation", {}).get("all_5state_pass"))),
            -int(r.get("pos_fb_clash_3A") == 0 and r.get("pos_core_fuc_c45") == 0),
            -float(r.get("evaluation", {}).get("delta_n624_over_n523", -9.0)),
            -float(r.get("evaluation", {}).get("delta_intra_min", -9.0)),
        )
    )
    finalists = results[: int(top_k)]
    prepped: list[dict[str, Any]] = []
    for fin in finalists:
        cid = str(fin["cand_id"])
        b_chains = tuple(str(c) for c in (fin.get("binder_chains") or ["B"]))
        state_pdbs: dict[str, Any] = {}
        for st in md_states:
            st_rec = (fin.get("states") or {}).get(st, {})
            cif_str = st_rec.get("model_cif")
            if not cif_str or not Path(cif_str).exists():
                continue
            cand_json_candidates = [
                staged_5state_dir / "af3_5state_inputs" / cid / f"{cid}_{st}.json",
                stage2_work_dir / "af3_comp_inputs" / f"{cid}_{st}.json",
                stage2_work_dir / "pos_inputs" / f"{cid}_{st}.json",
            ]
            json_p = next((p for p in cand_json_candidates if p.exists()), None)
            if json_p is None:
                continue
            out_pdb = out_dir / cid / f"{cid}_{st}_amber_glycam.pdb"
            meta = prepare_stage3_md_pdb(Path(cif_str), json_p, out_pdb, binder_chains=b_chains)
            state_pdbs[st] = meta
        prepped.append({"cand_id": cid, "binder_chains": list(b_chains), "states": state_pdbs})

    manifest = {
        "generated_utc": _utc_now(),
        "stage2_scores_json": str(stage2_scores_json),
        "top_k": int(top_k),
        "md_states": list(md_states),
        "finalists": prepped,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wave14c_stage3_md_prep_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 14C 5-State Competitor AF3 Counter-Screen Generator & Runner.")
    ap.add_argument("--dry-run", action="store_true", help="Verify N624 & N523 cut-scars/MSAs and emit 6-state AF3 JSONs.")
    ap.add_argument("--run-selected", action="store_true", help="Run Stage 2 5-State AF3 counter-screen on --cand-ids.")
    ap.add_argument("--score-selected", action="store_true", help="Score existing Stage 2 5-State outputs.")
    ap.add_argument("--prep-stage3-md", action="store_true", help="Prep Stage 3 explicit-solvent MD PDBs for top finalists.")
    ap.add_argument("--md-out-dir", type=Path, default=Path("<DATA_ROOT>/pd/runs/wave14c_stage3_md_prep"))
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--cand-ids", nargs="+", default=[])
    ap.add_argument("--design-manifest", type=Path, default=None, help="Optional design manifest JSON path.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_COUNTERSCREEN_OUT_DIR)
    ap.add_argument("--work-dir", type=Path, default=Path("<DATA_ROOT>/pd/runs/wave14c_stage2_5state"))
    ap.add_argument("--scores-json", type=Path, default=None)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--full-bare-json", type=Path, default=DEFAULT_WORK_FULL_BARE_JSON)
    ap.add_argument("--n523-msa-json", type=Path, default=DEFAULT_N523_MSA_JSON)
    ap.add_argument("--gal3-msa-json", type=Path, default=w14b.DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--asgpr-msa-json", type=Path, default=w14b.DEFAULT_ASGPR_MSA_JSON)
    ap.add_argument("--gpu-lock-path", type=Path, default=Path("<DATA_ROOT>/tmp/wave12_gpu.lock"))
    ap.add_argument("--num-recycles", type=int, default=5)
    ap.add_argument("--num-diffusion-samples", type=int, default=5)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    if args.run_selected or args.score_selected:
        if not args.cand_ids:
            ap.error("--cand-ids required with --run-selected / --score-selected")
        scores_out = args.scores_json or (args.work_dir / "wave14c_stage2_5state_scores.json")
        if args.score_selected:
            cands = _resolve_selected_candidates(
                args.cand_ids,
                track_b_manifest=Path("<DATA_ROOT>/pd/runs/wave14c_track_b_prep/wave14b_design_manifest.json"),
                rfd3_stage0_passed=Path("<DATA_ROOT>/pd/runs/wave14c_rfd3_real_designs/wave14c_stage0_passed.json"),
            )
            fb_cif = w14.resolve_full_bare_cif(args.full_bare_cif)
            fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
            ctld_fb_map = structure.load_full_bare_steric_map(
                fb_cif, s4_range=(410, 548), exclude_ranges=((410, 548),)
            )
            comp_in_dir = args.work_dir / "af3_comp_inputs"
            all_out_dirs = [
                args.work_dir / "af3_comp_out",
                Path("<DATA_ROOT>/pd/runs/wave14c_track_b_verify/pos_out"),
                Path("<DATA_ROOT>/pd/runs/wave14c_track_b_stage1/af3_pos_out"),
                Path("<DATA_ROOT>/pd/runs/wave14c_rfd3_real_designs/af3_stage1_out"),
            ]
            results = []
            for cand in cands:
                cid = str(cand["cand_id"])
                st_map = {
                    st: (
                        args.out_dir / "af3_5state_inputs" / cid / f"{cid}_{st}.json"
                        if (args.out_dir / "af3_5state_inputs" / cid / f"{cid}_{st}.json").exists()
                        else (
                            Path(str(cand["stage1_pos_json"]))
                            if st == "pos_n624_a3g3f" and cand.get("stage1_pos_json")
                            else comp_in_dir / f"{cid}_{st}.json"
                        )
                    )
                    for st in COUNTERSCREEN_STATES
                }
                results.append(
                    score_stage2_5state_candidate(
                        cand,
                        state_inputs=st_map,
                        af3_out_dirs=all_out_dirs,
                        full_bare_map=fb_map,
                        ctld_full_bare_map=ctld_fb_map,
                    )
                )
            payload = {"scored_utc": _utc_now(), "n_candidates": len(results), "results": results}
            scores_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[{_utc_now()}] Scored {len(results)} candidates -> {scores_out}")
            return 0

        rep = run_stage2_selected_counterscreen(
            cand_ids=args.cand_ids,
            work_dir=args.work_dir,
            out_json=scores_out,
            staged_5state_dir=args.out_dir,
            full_bare_cif=args.full_bare_cif,
            full_bare_json=args.full_bare_json,
            n523_msa_json=args.n523_msa_json,
            gpu_lock_path=args.gpu_lock_path,
            num_recycles=args.num_recycles,
            num_diffusion_samples=args.num_diffusion_samples,
            seed=args.seed,
            force=args.force,
        )
        print(
            f"[{_utc_now()}] Stage 2 5-State complete: pass={rep['n_all_5state_pass']}/{rep['n_candidates']} "
            f"winners={rep['winner_ids']} -> {scores_out}"
        )
        return 0

    if args.prep_stage3_md:
        scores_in = args.scores_json or (args.work_dir / "wave14c_stage2_5state_scores.json")
        md_rep = prep_stage3_md_bundle(
            stage2_scores_json=scores_in,
            out_dir=args.md_out_dir,
            top_k=args.top_k,
            stage2_work_dir=args.work_dir,
            staged_5state_dir=args.out_dir,
        )
        print(
            f"[{_utc_now()}] Stage 3 MD prep complete: {len(md_rep['finalists'])} finalists -> "
            f"{args.md_out_dir / 'wave14c_stage3_md_prep_manifest.json'}"
        )
        return 0

    if not args.dry_run:
        ap.error("Specify --dry-run, --run-selected, --score-selected, or --prep-stage3-md.")

    rep = generate_counterscreen_bundle(
        design_manifest_json=args.design_manifest,
        out_dir=args.out_dir,
        full_bare_cif=args.full_bare_cif,
        full_bare_json=args.full_bare_json,
        n523_msa_json=args.n523_msa_json,
        gal3_msa_json=args.gal3_msa_json,
        asgpr_msa_json=args.asgpr_msa_json,
        seed=args.seed,
    )
    print(
        f"[{_utc_now()}] Wave 14C 5-state counterscreen prep complete: {rep['n_candidates']} candidate(s) "
        f"(N624_MSA={rep['n624_msa_homolog_rows']}, N523_MSA={rep['n523_msa_homolog_rows']}) "
        f"-> {args.out_dir / 'wave14b_5state_manifest.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
