#!/usr/bin/env python3
"""Wave 12 Move 1: Control A (target N_MSA=1 + full994 template) & Rapid A2_step26 x 099_R2 DI/Linear Probe.

Part 1a — Control A (2 seeds [101, 102] on full994_n624):
  - Tests promoted A2_step26 (126 aa, 0/0/0) on intact full994_n624 with query-only target MSA
    (target N_MSA=1) + full994 structural template (full_bare_model.cif patched with ISO-8601
    _pdbx_audit_revision_history.revision_date), directly diagnosing whether the 18,499-row
    target MSA vs template explains full994 glycan ipTM differences vs Sushi4.

Part 1b — Rapid A2_step26 x 099_R2 Rigid Domain Insertion + Short Non-GS Linear Probe:
  - Measured geometry from relaxed A2_step26 (Sushi4_holo) and bound 099_R2 (Wave 10 full994_n624):
      * A2_step26: 126 aa, d_NC = 8.94 A, 4 opposite-face exposed loops (rASA >= 0.50, gly_d >= 20 A)
      * 099_R2:     79 aa, d_NC = 26.64 A (> 14 A, opposite-end FN3/Ig topology; 0/0/0 hygiene)
      * Superposed min heavy-atom separation = 13.06 A (zero inter-domain steric clash)
      * Minimal linear terminus span: 099_C(79) -> A2_N(1) = 54.8 A (vs A2_C -> 099_N = 60.4 A)
  - 4 constructs (ALL 0 Cys / 0 Pro / 0 N-X-S/T sequon, ZERO GS-linkers):
      1. DI_A2cut27_099  : A2[1..27] - EAA - 099_R2 - AEA - A2[28..126] (211 aa; loop Q27|G28, rASA=0.51, gly=24.7A)
      2. DI_A2cut75_099  : A2[1..75] - AQA - 099_R2 - EAA - A2[76..126] (211 aa; loop K75|G76, rASA=0.75, gly=22.3A)
      3. DI_A2cut98_099  : A2[1..98] - EAA - 099_R2 - AQA - A2[99..126] (211 aa; loop A98|G99, rASA=0.55, gly=20.3A)
      4. LIN_099_EAAAK_A2: 099_R2 - EAAAK - A2_step26                   (210 aa; short rigid helical non-GS linear)
  - Evaluated on 2 seeds [101, 102]:
      * Pass 1 (buckets=(256, 512)): apo monomer + apo 2x homodimer (ipSAE < 0.30, ipTM < 0.25)
      * Pass 2 (buckets=(1280, 1536)): Control A (full994_n624, target N_MSA=1 + full994 template)
        + Part 1b full994_n624 & full994_bare (18,499-row target MSA, pairedMsa="", templates=[], N_MSA=1 binder).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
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
import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import run_wave11_phase3_final_val as fv  # noqa: E402
from af3_hall import predictor, proposals, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

# Verified promoted Option A lead (126 aa, 0/0/0, 5/5 strict stereo, 0 clashes on full994)
A2_STEP26_SEQ = (
    "AKKIALVLTADATRAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVANSDW"
    "AEAVTATVLSLKGDGAIVFGNWGGSAAIVAQLRAAGIATIRISDEDTDAQVRAKVDALIAQIE"
)
# Verified Wave 10 detuned Sushi4/5 binder 099_R2 (79 aa, 0/0/0, d_NC=26.64 A > 14 A)
M2_099_R2_SEQ = (
    "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFE"
    "LIKDGKVLATVTVTND"
)

A2_D_NC_A = 8.94
M2_099_D_NC_A = 26.64
PROBE_SEEDS: tuple[int, ...] = (101, 102)

DEFAULT_MODEL_DIR = "/opt/soft/alphafold3/models"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_move1_a2_di_probe")
DEFAULT_BASELINE_FINAL_VAL = Path("<DATA_ROOT>/pd/runs/wave11_optionA_final_val/wave11_phase3_final_val.json")
DEFAULT_LOCAL_FULL_BARE_CIF = fv.DEFAULT_LOCAL_FULL_BARE_CIF

# Canonical Factor C mature full994 (1..994, UniProt - 25) domain windows imported from b1
SUSHI4_RANGES: tuple[tuple[int, int], ...] = (b1.FB_S4_RANGE,)            # (549, 611)
SUSHI5_CORE_RANGES: tuple[tuple[int, int], ...] = b1.FB_S5_CORE_RANGES    # ((612, 629), (670, 726))
CTLD_RANGES: tuple[tuple[int, int], ...] = (b1.FB_CTLD_RANGE,)            # (411, 548)


def build_wave12_move1_constructs() -> list[dict[str, Any]]:
    """Construct 3 short rigid non-GS dual-tethered DIs + 1 short rigid non-GS linear comparator."""
    proposals.validate_binder_seq(A2_STEP26_SEQ, "A2_step26", exclude_aa="CP", forbid_sequon=True)
    proposals.validate_binder_seq(M2_099_R2_SEQ, "099_R2", exclude_aa="CP", forbid_sequon=True)
    assert len(A2_STEP26_SEQ) == 126
    assert len(M2_099_R2_SEQ) == 79

    di_specs = [
        ("DI_A2cut27_099", 27, "EAA", "AEA", "A2 alpha1-beta2 loop Q27|G28 (rASA=0.51, gly=24.7A)"),
        ("DI_A2cut75_099", 75, "AQA", "EAA", "A2 alpha3-beta4 loop K75|G76 (rASA=0.75, gly=22.3A)"),
        ("DI_A2cut98_099", 98, "EAA", "AQA", "A2 alpha4-beta5 Sushi5-facing loop A98|G99 (rASA=0.55, gly=20.3A)"),
    ]
    constructs: list[dict[str, Any]] = []
    for cid, cut, l1, l2, note in di_specs:
        for lname, lseq in (("L1", l1), ("L2", l2)):
            if "GS" in lseq or "SG" in lseq:
                raise ValueError(f"{cid} {lname}={lseq!r} contains forbidden GS/SG linker motif")
        seg1 = A2_STEP26_SEQ[:cut]
        seg2 = A2_STEP26_SEQ[cut:]
        full_seq = seg1 + l1 + M2_099_R2_SEQ + l2 + seg2
        proposals.validate_binder_seq(full_seq, cid, exclude_aa="CP", forbid_sequon=True)
        m2_start = cut + len(l1) + 1
        m2_end = m2_start + len(M2_099_R2_SEQ) - 1
        m1_seg2_start = m2_end + len(l2) + 1
        m1_seg2_end = len(full_seq)
        constructs.append(
            {
                "construct_id": cid,
                "architecture": "rigid_DI",
                "cut_1based": cut,
                "linkers": [l1, l2],
                "sequence": full_seq,
                "length": len(full_seq),
                "hygiene_000": f"{full_seq.count('C')}/{full_seq.count('P')}/{proposals.sequon_count(full_seq)}",
                "m1_ranges_1based": [(1, cut), (m1_seg2_start, m1_seg2_end)],
                "m2_ranges_1based": [(m2_start, m2_end)],
                "a2_d_nc_A": A2_D_NC_A,
                "m2_099_d_nc_A": M2_099_D_NC_A,
                "note": note,
            }
        )

    # Short rigid helical non-GS linear comparator in minimal-distance order (099_C -> A2_N = 54.8 A)
    lin_linker = "EAAAK"
    if "GS" in lin_linker or "SG" in lin_linker:
        raise ValueError(f"Linear linker {lin_linker!r} contains forbidden GS/SG motif")
    lin_seq = M2_099_R2_SEQ + lin_linker + A2_STEP26_SEQ
    proposals.validate_binder_seq(lin_seq, "LIN_099_EAAAK_A2", exclude_aa="CP", forbid_sequon=True)
    m1_lin_start = len(M2_099_R2_SEQ) + len(lin_linker) + 1
    constructs.append(
        {
            "construct_id": "LIN_099_EAAAK_A2",
            "architecture": "rigid_linear",
            "cut_1based": None,
            "linkers": [lin_linker],
            "sequence": lin_seq,
            "length": len(lin_seq),
            "hygiene_000": f"{lin_seq.count('C')}/{lin_seq.count('P')}/{proposals.sequon_count(lin_seq)}",
            "m1_ranges_1based": [(m1_lin_start, len(lin_seq))],
            "m2_ranges_1based": [(1, len(M2_099_R2_SEQ))],
            "a2_d_nc_A": A2_D_NC_A,
            "m2_099_d_nc_A": M2_099_D_NC_A,
            "note": "Short rigid helical non-GS linear comparator (099_R2-EAAAK-A2_step26; min span 54.8 A, d_NC(099)=26.64 A > 14 A)",
        }
    )
    return constructs


def prepare_af3_template_mmcif(cif_path: Path, *, revision_date: str = "2020-01-01") -> str:
    """Read an mmCIF file and ensure `_pdbx_audit_revision_history.revision_date` exists after `data_`."""
    lines = cif_path.read_text(encoding="utf-8").splitlines()
    if any("_pdbx_audit_revision_history" in ln for ln in lines[:80]):
        return "\n".join(lines) + "\n"
    data_idx = next((i for i, ln in enumerate(lines) if ln.startswith("data_")), None)
    if data_idx is None:
        raise ValueError(f"Template mmCIF {cif_path} missing data_ block header")
    patch = [
        "#",
        "loop_",
        "_pdbx_audit_revision_history.ordinal",
        "_pdbx_audit_revision_history.revision_date",
        f"1 {revision_date}",
        "#",
    ]
    out_lines = lines[: data_idx + 1] + patch + lines[data_idx + 1 :]
    return "\n".join(out_lines) + "\n"


def build_control_a_template_af3_json(
    *,
    name: str,
    target_seq: str,
    target_template_mmcif: str,
    binder_seq: str,
    seed: int,
) -> dict[str, Any]:
    """Build Control A intact full994_n624 JSON: target N_MSA=1 + full994 structural template, binder N_MSA=1."""
    proposals.validate_binder_seq(binder_seq, name, exclude_aa="CP", forbid_sequon=True)
    n_t = len(target_seq)
    if n_t != 994:
        raise ValueError(f"Expected 994-aa Factor C target, got {n_t}")
    target_msa_fields = (
        f">A\n{target_seq}\n",
        "",
        [
            {
                "mmcif": target_template_mmcif,
                "queryIndices": list(range(n_t)),
                "templateIndices": list(range(n_t)),
            }
        ],
    )
    binder_msa_fields = (f">B\n{binder_seq}\n", "", [])
    return b1.build_batch1_af3_json(
        name=name,
        target_seq=target_seq,
        target_msa_fields=target_msa_fields,
        binder_seq=binder_seq,
        binder_msa_fields=binder_msa_fields,
        glycan_anchors_1based=(fp.FULL994_N624_POS,),
        seed=int(seed),
    )


def build_apo_monomer_af3_json(name: str, seq: str, seed: int) -> dict[str, Any]:
    """Build single-chain apo monomer AF3 v2 JSON (N_MSA=1, pairedMsa='', templates=[])."""
    proposals.validate_binder_seq(seq, name, exclude_aa="CP", forbid_sequon=True)
    return {
        "dialect": "alphafold3",
        "version": 2,
        "name": name,
        "modelSeeds": [int(seed)],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": f">A\n{seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }


def _expand_1based_ranges(ranges_1based: Sequence[tuple[int, int]]) -> set[int]:
    out: set[int] = set()
    for lo, hi in ranges_1based:
        out.update(range(int(lo), int(hi) + 1))
    return out


def _min_contact_pairs(xyz_a: np.ndarray, xyz_b: np.ndarray, cutoff: float) -> int:
    if len(xyz_a) == 0 or len(xyz_b) == 0:
        return 0
    d2 = np.sum((xyz_a[:, None, :] - xyz_b[None, :, :]) ** 2, axis=-1)
    return int(np.sum(d2 < float(cutoff) ** 2))


def score_split_domain_full994_holo(
    cif_path: Path,
    *,
    m1_ranges_1based: Sequence[tuple[int, int]],
    m2_ranges_1based: Sequence[tuple[int, int]],
    has_n624_glycan: bool,
    glycan_chain_ids: Sequence[str] | None = None,
    anchor_res_1based: int = fp.FULL994_N624_POS,
    expected_n_sugars: int = 12,
) -> dict[str, Any]:
    """Score discontinuous (DI) or linear M1+M2 binder on intact full994_{n624,n523_only,dual,bare}.

    Pass `glycan_chain_ids=tuple('CDEFGHIJKLMN')` when a non-glycan ligand such as Chain O (`CA`)
    is present so Chain O never inflates `glycan_chains` or triggers false `gly_clash_22A`.
    """
    cx = structure.load_structure(
        cif_path,
        target_chain="A",
        binder_chain="B",
        glycan_chain_ids=glycan_chain_ids,
    )
    t_ch = cx.target
    b_ch = cx.binder
    m1_set = _expand_1based_ranges(m1_ranges_1based)
    m2_set = _expand_1based_ranges(m2_ranges_1based)

    def _chain_subset_xyz(ch: structure.ChainAtoms, resid_set: set[int]) -> np.ndarray:
        idxs = [ch._res_atom_indices[i] for i, rid in enumerate(ch.resids) if int(rid) in resid_set]
        if not idxs:
            return np.zeros((0, 3), dtype=np.float64)
        return ch.xyz[np.concatenate(idxs)]

    m1_xyz = _chain_subset_xyz(b_ch, m1_set)
    m2_xyz = _chain_subset_xyz(b_ch, m2_set)
    b_all_xyz = b_ch.xyz

    s4_xyz = _chain_subset_xyz(t_ch, _expand_1based_ranges(SUSHI4_RANGES))
    s5_xyz = _chain_subset_xyz(t_ch, _expand_1based_ranges(SUSHI5_CORE_RANGES))
    ctld_xyz = _chain_subset_xyz(t_ch, _expand_1based_ranges(CTLD_RANGES))
    t_all_xyz = t_ch.xyz
    g_xyz = cx.glycan_xyz

    res: dict[str, Any] = {
        "m1_n624_c45": _min_contact_pairs(m1_xyz, g_xyz, 4.5) if has_n624_glycan else 0,
        "m2_n624_c45": _min_contact_pairs(m2_xyz, g_xyz, 4.5) if has_n624_glycan else 0,
        "m1_prot_c45": _min_contact_pairs(m1_xyz, t_all_xyz, 4.5),
        "m2_s4_c45": _min_contact_pairs(m2_xyz, s4_xyz, 4.5),
        "m2_s5_c45": _min_contact_pairs(m2_xyz, s5_xyz, 4.5),
        "m2_prot_c45": _min_contact_pairs(m2_xyz, t_all_xyz, 4.5),
        "ctld_c45": _min_contact_pairs(b_all_xyz, ctld_xyz, 4.5),
        "prot_clash_22A": _min_contact_pairs(b_all_xyz, t_all_xyz, 2.2),
        "gly_clash_22A": _min_contact_pairs(b_all_xyz, g_xyz, 2.2) if has_n624_glycan else 0,
    }
    res["clash_22A"] = int(res["prot_clash_22A"] + res["gly_clash_22A"])
    if has_n624_glycan:
        st = structure.evaluate_glyco_stereo(
            cx,
            anchor_res_1based=int(anchor_res_1based),
            expected_n_sugars=int(expected_n_sugars),
            raw_af3_mode=True,
        )
        res["n_glycan_chains_loaded"] = len(cx.glycan_chains)
        res["core_contacted_stereo_ok"] = int(st["core_contacted_stereo_ok"])
        res["stereo_hard_fail"] = bool(st["stereo_hard_fail"])
        res["stereo_hard_fail_reasons"] = list(st["stereo_hard_fail_reasons"])
    else:
        res["n_glycan_chains_loaded"] = len(cx.glycan_chains)
        res["core_contacted_stereo_ok"] = 1
        res["stereo_hard_fail"] = False
        res["stereo_hard_fail_reasons"] = []
    return res


def score_apo_monomer(
    cif_path: Path,
    summary_conf: dict[str, Any],
    conf: dict[str, Any],
    *,
    m1_ranges_1based: Sequence[tuple[int, int]],
    m2_ranges_1based: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """Extract apo monomer pLDDT (overall, M1, optional M2), pTM, and M1<->M2 inter-domain heavy-atom contacts.

    W11-46: Safely handles single-domain constructs with empty `m2_ranges_1based=[]` (returns `apo_plddt_m2=None`
    and `apo_intra_m1_m2_c45=0` instead of crashing `np.concatenate([])`).
    """
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="A")
    ch = cx.target
    m1_set = _expand_1based_ranges(m1_ranges_1based)
    m2_set = _expand_1based_ranges(m2_ranges_1based)
    m1_parts = [ch._res_atom_indices[i] for i, rid in enumerate(ch.resids) if int(rid) in m1_set]
    m2_parts = [ch._res_atom_indices[i] for i, rid in enumerate(ch.resids) if int(rid) in m2_set]
    m1_idx = np.concatenate(m1_parts) if m1_parts else np.zeros(0, dtype=np.int64)
    m2_idx = np.concatenate(m2_parts) if m2_parts else np.zeros(0, dtype=np.int64)

    atom_plddts = np.asarray(conf.get("atom_plddts") or [], dtype=np.float64)
    if len(atom_plddts) == len(ch.xyz) and len(atom_plddts) > 0:
        plddt_mean = float(np.mean(atom_plddts))
        plddt_m1 = float(np.mean(atom_plddts[m1_idx])) if len(m1_idx) else plddt_mean
        plddt_m2: float | None = float(np.mean(atom_plddts[m2_idx])) if len(m2_idx) else None
        # Scale consistently to 0..100
        if plddt_mean <= 1.0:
            plddt_mean *= 100.0
            plddt_m1 *= 100.0
            if plddt_m2 is not None:
                plddt_m2 *= 100.0
    else:
        plddt_mean = plddt_m1 = 0.0
        plddt_m2 = 0.0 if len(m2_idx) else None
    intra_c45 = _min_contact_pairs(ch.xyz[m1_idx], ch.xyz[m2_idx], 4.5) if (len(m1_idx) and len(m2_idx)) else 0
    return {
        "apo_plddt": round(plddt_mean, 2),
        "apo_plddt_m1": round(plddt_m1, 2),
        "apo_plddt_m2": None if plddt_m2 is None else round(plddt_m2, 2),
        "apo_ptm": round(float(summary_conf.get("ptm") or 0.0), 4),
        "apo_intra_m1_m2_c45": int(intra_c45),
    }


def _count_a3m_seqs(a3m: str) -> int:
    return sum(1 for ln in a3m.splitlines() if ln.startswith(">"))


def _load_a2_baseline(baseline_json: Path | None) -> dict[str, Any] | None:
    if baseline_json is None or not baseline_json.exists():
        return None
    raw = json.loads(baseline_json.read_text(encoding="utf-8"))
    for ag in raw.get("candidates_summary") or []:
        if ag.get("cand_id") == "A2_step26":
            return {
                "source": str(baseline_json),
                "f994_n624_g_ip_mean": ag.get("f994_n624_g_ip_mean"),
                "f994_n624_g_ip_min": ag.get("f994_n624_g_ip_min"),
                "f994_n624_c45_mean": ag.get("f994_n624_c45_mean"),
                "f994_n624_prot_c45_mean": ag.get("f994_n624_prot_c45_mean"),
                "f994_n624_ctld_max": ag.get("f994_n624_ctld_max"),
                "f994_n624_clash22_max": ag.get("f994_n624_clash22_max"),
                "f994_bare_ov_mean": ag.get("f994_bare_ov_mean"),
                "s4_g_ip_mean": ag.get("s4_g_ip_mean"),
            }
    return None


def run_dry_check(
    *,
    full_bare_cif: Path,
    full_bare_json: Path,
    baseline_json: Path | None = DEFAULT_BASELINE_FINAL_VAL,
) -> dict[str, Any]:
    """Strict zero-GPU preflight check verifying hygiene, linkers, Control A template, and Part 1b specs."""
    fb_cif = full_bare_cif if full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {full_bare_cif} or {DEFAULT_LOCAL_FULL_BARE_CIF}")

    fb_seq, fb_msa, msa_on_host = fv._load_full994_seq_and_msa(
        full_bare_json, fb_cif, allow_cif_fallback=True
    )
    target_n_msa = _count_a3m_seqs(fb_msa[0])
    if msa_on_host and target_n_msa < 10000:
        raise ValueError(f"Expected full ~18,499-row Factor C MSA on host, got {target_n_msa}")
    if fb_msa[1] != "" or fb_msa[2] != []:
        raise ValueError("Part 1b full994 target MSA must have pairedMsa='' and templates=[]")

    tpl_mmcif = prepare_af3_template_mmcif(fb_cif)
    assert "_pdbx_audit_revision_history.revision_date" in tpl_mmcif

    # Verify Control A JSON
    ctl_a = build_control_a_template_af3_json(
        name="dry_control_a_a2_step26_s101",
        target_seq=fb_seq,
        target_template_mmcif=tpl_mmcif,
        binder_seq=A2_STEP26_SEQ,
        seed=101,
    )
    ctl_prots = [e["protein"] for e in ctl_a["sequences"] if "protein" in e]
    assert len(ctl_prots) == 2
    assert _count_a3m_seqs(ctl_prots[0]["unpairedMsa"]) == 1
    assert ctl_prots[0]["pairedMsa"] == ""
    assert len(ctl_prots[0]["templates"]) == 1
    assert len(ctl_prots[0]["templates"][0]["queryIndices"]) == 994
    assert len(ctl_prots[0]["templates"][0]["templateIndices"]) == 994
    assert _count_a3m_seqs(ctl_prots[1]["unpairedMsa"]) == 1
    assert ctl_prots[1]["pairedMsa"] == "" and ctl_prots[1]["templates"] == []
    assert len([e for e in ctl_a["sequences"] if "ligand" in e]) == 12
    assert ctl_a["bondedAtomPairs"][0][0] == ["A", fp.FULL994_N624_POS, "ND2"]

    # Verify all 4 Part 1b constructs
    constructs = build_wave12_move1_constructs()
    c_reports: list[dict[str, Any]] = []
    for c in constructs:
        cid = c["construct_id"]
        seq = c["sequence"]
        proposals.validate_binder_seq(seq, cid, exclude_aa="CP", forbid_sequon=True)
        for lk in c["linkers"]:
            assert "GS" not in lk and "SG" not in lk

        apo_pl = build_apo_monomer_af3_json(f"dry_apo_{cid}".lower(), seq, seed=101)
        assert _count_a3m_seqs(apo_pl["sequences"][0]["protein"]["unpairedMsa"]) == 1
        assert apo_pl["sequences"][0]["protein"]["pairedMsa"] == ""

        hd_pl = fv.build_apo_homodimer_af3_json(f"dry_hd_{cid}".lower(), seq, seed=101)
        assert 2 * len(seq) <= 512, f"Homodimer tokens {2 * len(seq)} > 512"
        assert all(e["protein"]["pairedMsa"] == "" and e["protein"]["templates"] == [] for e in hd_pl["sequences"])

        b_msa = (f">B\n{seq}\n", "", [])
        pl_n624 = b1.build_batch1_af3_json(
            name=f"dry_n624_{cid}".lower(),
            target_seq=fb_seq,
            target_msa_fields=fb_msa,
            binder_seq=seq,
            binder_msa_fields=b_msa,
            glycan_anchors_1based=(fp.FULL994_N624_POS,),
            seed=101,
        )
        pl_bare = b1.build_batch1_af3_json(
            name=f"dry_bare_{cid}".lower(),
            target_seq=fb_seq,
            target_msa_fields=fb_msa,
            binder_seq=seq,
            binder_msa_fields=b_msa,
            glycan_anchors_1based=(),
            seed=101,
        )
        for pl, exp_lig in ((pl_n624, 12), (pl_bare, 0)):
            prots = [e["protein"] for e in pl["sequences"] if "protein" in e]
            assert _count_a3m_seqs(prots[0]["unpairedMsa"]) == target_n_msa
            assert _count_a3m_seqs(prots[1]["unpairedMsa"]) == 1
            assert all(p["pairedMsa"] == "" and p["templates"] == [] for p in prots)
            assert len([e for e in pl["sequences"] if "ligand" in e]) == exp_lig

        c_reports.append(
            {
                "construct_id": cid,
                "architecture": c["architecture"],
                "length": c["length"],
                "linkers": c["linkers"],
                "hygiene_000": c["hygiene_000"],
                "m1_ranges_1based": c["m1_ranges_1based"],
                "m2_ranges_1based": c["m2_ranges_1based"],
                "homodimer_tokens": 2 * len(seq),
                "full994_n624_tokens": 994 + len(seq) + 146,
            }
        )

    return {
        "status": "WAVE12_MOVE1_DRY_CHECK_PASS",
        "a2_step26_len": len(A2_STEP26_SEQ),
        "a2_step26_d_nc_A": A2_D_NC_A,
        "m2_099_r2_len": len(M2_099_R2_SEQ),
        "m2_099_r2_d_nc_A": M2_099_D_NC_A,
        "full994_msa_on_host": msa_on_host,
        "full994_target_n_msa": target_n_msa,
        "control_a_target_n_msa": 1,
        "control_a_template_patched": True,
        "n_constructs": len(c_reports),
        "seeds": list(PROBE_SEEDS),
        "baseline_a2_step26": _load_a2_baseline(baseline_json),
        "constructs": c_reports,
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Move 1 on work A100-80GB: Pass 1 (apo + homodimer) -> Pass 2 (Control A + full994_{n624,bare})."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    constructs = build_wave12_move1_constructs()
    baseline = _load_a2_baseline(args.baseline_json)

    fb_seq, fb_msa, _ = fv._load_full994_seq_and_msa(
        args.full_bare_json, args.full_bare_cif, allow_cif_fallback=False
    )
    target_n_msa = _count_a3m_seqs(fb_msa[0])
    tpl_mmcif = prepare_af3_template_mmcif(args.full_bare_cif)
    print(
        f"=== WAVE 12 MOVE 1 START (UTC={datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}, "
        f"target_N_MSA={target_n_msa}, n_constructs={len(constructs)}, seeds={list(PROBE_SEEDS)}) ===",
        flush=True,
    )

    apo_rows: list[dict[str, Any]] = []
    hd_rows: list[dict[str, Any]] = []
    control_a_rows: list[dict[str, Any]] = []
    f994_rows: list[dict[str, Any]] = []

    # -------------------- PASS 1: apo monomer + apo 2x homodimer (buckets=(256, 512)) --------------------
    print("=== PASS 1 (buckets=[256, 512]): apo monomer + apo 2x homodimer ===", flush=True)
    runner_p1 = predictor.AF3HotRunner(
        model_dir=args.model_dir,
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(256, 512),
        flash_attention="triton",
    )
    try:
        for c in constructs:
            cid = c["construct_id"]
            seq = c["sequence"]
            for sd in PROBE_SEEDS:
                t0 = time.time()
                jn = f"{cid}_apo_s{sd}".lower()
                pl = build_apo_monomer_af3_json(jn, seq, seed=sd)
                cp, sm, conf = rec._run_or_load_af3(runner_p1, args.run_dir / "pass1_apo" / cid, jn, pl)
                ar = score_apo_monomer(
                    cp, sm, conf,
                    m1_ranges_1based=c["m1_ranges_1based"],
                    m2_ranges_1based=c["m2_ranges_1based"],
                )
                row_a = {"construct_id": cid, "seed": sd, **ar, "cif": str(cp), "wall_s": round(time.time() - t0, 1)}
                apo_rows.append(row_a)
                m2_str = f"{row_a['apo_plddt_m2']:.1f}" if row_a["apo_plddt_m2"] is not None else "NA"
                print(
                    f"[APO {cid} s={sd}] ({row_a['wall_s']}s) pLDDT={row_a['apo_plddt']:.1f} "
                    f"(M1={row_a['apo_plddt_m1']:.1f} M2={m2_str}) "
                    f"pTM={row_a['apo_ptm']:.3f} intra_c45={row_a['apo_intra_m1_m2_c45']}",
                    flush=True,
                )

                t0 = time.time()
                jn_hd = f"{cid}_homodimer_s{sd}".lower()
                pl_hd = fv.build_apo_homodimer_af3_json(jn_hd, seq, seed=sd)
                cp_hd, sm_hd, conf_hd = rec._run_or_load_af3(runner_p1, args.run_dir / "pass1_homodimer" / cid, jn_hd, pl_hd)
                hr = fv.score_apo_homodimer(cp_hd, sm_hd, conf_hd)
                row_h = {"construct_id": cid, "seed": sd, **hr, "cif": str(cp_hd), "wall_s": round(time.time() - t0, 1)}
                hd_rows.append(row_h)
                print(
                    f"[HOMODIMER {cid} s={sd}] ({row_h['wall_s']}s) ipSAE={row_h['homodimer_ipSAE']:.4f} "
                    f"ipTM={row_h['homodimer_ipTM']:.4f} pass={row_h['homodimer_pass']}",
                    flush=True,
                )
    finally:
        m1a._release_af3_runner(runner_p1)
        del runner_p1
        gc.collect()

    # -------------------- PASS 2: Control A + Part 1b full994_{n624,bare} (buckets=(1280, 1536)) --------------------
    print("=== PASS 2 (buckets=[1280, 1536]): Control A (N_MSA=1+tpl) + Part 1b full994_{n624,bare} ===", flush=True)
    runner_p2 = predictor.AF3HotRunner(
        model_dir=args.model_dir,
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        buckets=(1280, 1536),
        flash_attention="triton",
    )
    try:
        # Part 1a: Control A
        for sd in PROBE_SEEDS:
            t0 = time.time()
            jn = f"control_a_a2_step26_nmsa1_tpl_n624_s{sd}"
            pl = build_control_a_template_af3_json(
                name=jn,
                target_seq=fb_seq,
                target_template_mmcif=tpl_mmcif,
                binder_seq=A2_STEP26_SEQ,
                seed=sd,
            )
            cp, sm, _ = rec._run_or_load_af3(runner_p2, args.run_dir / "pass2_control_a", jn, pl)
            ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
            geo = score_split_domain_full994_holo(
                cp,
                m1_ranges_1based=[(1, len(A2_STEP26_SEQ))],
                m2_ranges_1based=[],
                has_n624_glycan=True,
            )
            row_ca = {
                "cand_id": "ControlA_A2_step26_NMSA1_tpl",
                "seed": sd,
                "overall_iptm": float(ip["overall_ipTM"]),
                "prot_iptm": float(ip["prot_ipTM"]),
                "n624_glycan_iptm": float(ip["m1_glyco_ipTM"]),
                "m1_n624_c45": int(geo["m1_n624_c45"]),
                "m1_prot_c45": int(geo["m1_prot_c45"]),
                "ctld_c45": int(geo["ctld_c45"]),
                "clash_22A": int(geo["clash_22A"]),
                "core_contacted_stereo_ok": int(geo["core_contacted_stereo_ok"]),
                "stereo_hard_fail": bool(geo["stereo_hard_fail"]),
                "cif": str(cp),
                "wall_s": round(time.time() - t0, 1),
            }
            control_a_rows.append(row_ca)
            print(
                f"[CONTROL_A s={sd}] ({row_ca['wall_s']}s) n624_g={row_ca['n624_glycan_iptm']:.3f} "
                f"ov={row_ca['overall_iptm']:.3f} prot={row_ca['prot_iptm']:.3f} "
                f"c45={row_ca['m1_n624_c45']} prot_c45={row_ca['m1_prot_c45']} "
                f"ctld={row_ca['ctld_c45']} c22={row_ca['clash_22A']} stereo_ok={row_ca['core_contacted_stereo_ok']}",
                flush=True,
            )

        # Part 1b: 4 A2 x 099_R2 constructs on full994_n624 & full994_bare
        for c in constructs:
            cid = c["construct_id"]
            seq = c["sequence"]
            b_msa = (f">B\n{seq}\n", "", [])
            for mode, anchors in (("full994_n624", (fp.FULL994_N624_POS,)), ("full994_bare", ())):
                has_gly = bool(anchors)
                for sd in PROBE_SEEDS:
                    t0 = time.time()
                    jn = f"{cid}_{mode}_s{sd}".lower()
                    pl = b1.build_batch1_af3_json(
                        name=jn,
                        target_seq=fb_seq,
                        target_msa_fields=fb_msa,
                        binder_seq=seq,
                        binder_msa_fields=b_msa,
                        glycan_anchors_1based=anchors,
                        seed=sd,
                    )
                    cp, sm, _ = rec._run_or_load_af3(runner_p2, args.run_dir / "pass2_part1b" / mode / cid, jn, pl)
                    if has_gly:
                        ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
                        ov_ip = float(ip["overall_ipTM"])
                        pr_ip = float(ip["prot_ipTM"])
                        gl_ip = float(ip["m1_glyco_ipTM"])
                    else:
                        ov_ip = float(sm.get("iptm") or 0.0)
                        pr_ip = ov_ip
                        gl_ip = 0.0
                    geo = score_split_domain_full994_holo(
                        cp,
                        m1_ranges_1based=c["m1_ranges_1based"],
                        m2_ranges_1based=c["m2_ranges_1based"],
                        has_n624_glycan=has_gly,
                    )
                    row_f = {
                        "construct_id": cid,
                        "mode": mode,
                        "seed": sd,
                        "overall_iptm": ov_ip,
                        "prot_iptm": pr_ip,
                        "n624_glycan_iptm": gl_ip,
                        **geo,
                        "cif": str(cp),
                        "wall_s": round(time.time() - t0, 1),
                    }
                    f994_rows.append(row_f)
                    print(
                        f"[P1B {cid} {mode} s={sd}] ({row_f['wall_s']}s) ov={ov_ip:.3f} g_ip={gl_ip:.3f} "
                        f"m1_g45={row_f['m1_n624_c45']} m2_s4={row_f['m2_s4_c45']} m2_s5={row_f['m2_s5_c45']} "
                        f"ctld={row_f['ctld_c45']} c22={row_f['clash_22A']} stereo={row_f['core_contacted_stereo_ok']}",
                        flush=True,
                    )
    finally:
        m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    # -------------------- AGGREGATE & WRITE OUTPUTS --------------------
    ctl_a_summary = {
        "n_seeds": len(control_a_rows),
        "n624_g_ip_mean": round(float(np.mean([r["n624_glycan_iptm"] for r in control_a_rows])), 4),
        "n624_ov_mean": round(float(np.mean([r["overall_iptm"] for r in control_a_rows])), 4),
        "n624_c45_mean": round(float(np.mean([r["m1_n624_c45"] for r in control_a_rows])), 1),
        "n624_prot_c45_mean": round(float(np.mean([r["m1_prot_c45"] for r in control_a_rows])), 1),
        "ctld_max": int(max(r["ctld_c45"] for r in control_a_rows)),
        "clash22_max": int(max(r["clash_22A"] for r in control_a_rows)),
        "core_stereo_ok_cnt": int(sum(int(r["core_contacted_stereo_ok"]) for r in control_a_rows)),
        "baseline_18499_msa": baseline,
    }
    if baseline and baseline.get("f994_n624_g_ip_mean") is not None:
        ctl_a_summary["delta_g_ip_vs_18499_msa"] = round(
            ctl_a_summary["n624_g_ip_mean"] - float(baseline["f994_n624_g_ip_mean"]), 4
        )

    part1b_summary: list[dict[str, Any]] = []
    for c in constructs:
        cid = c["construct_id"]
        asub = [r for r in apo_rows if r["construct_id"] == cid]
        hsub = [r for r in hd_rows if r["construct_id"] == cid]
        fn = [r for r in f994_rows if r["construct_id"] == cid and r["mode"] == "full994_n624"]
        fb = [r for r in f994_rows if r["construct_id"] == cid and r["mode"] == "full994_bare"]
        n624_ov = round(float(np.mean([r["overall_iptm"] for r in fn])), 4)
        n624_g = round(float(np.mean([r["n624_glycan_iptm"] for r in fn])), 4)
        bare_ov = round(float(np.mean([r["overall_iptm"] for r in fb])), 4)
        part1b_summary.append(
            {
                "construct_id": cid,
                "architecture": c["architecture"],
                "length": c["length"],
                "linkers": ",".join(c["linkers"]),
                "hygiene_000": c["hygiene_000"],
                "apo_plddt_min": round(float(np.min([r["apo_plddt"] for r in asub])), 2),
                "apo_plddt_m1_min": round(float(np.min([r["apo_plddt_m1"] for r in asub])), 2),
                "apo_plddt_m2_min": (
                    round(float(np.min([r["apo_plddt_m2"] for r in asub if r["apo_plddt_m2"] is not None])), 2)
                    if any(r["apo_plddt_m2"] is not None for r in asub)
                    else None
                ),
                "apo_intra_c45_max": int(max(r["apo_intra_m1_m2_c45"] for r in asub)),
                "homodimer_ipsae_max": round(float(np.max([r["homodimer_ipSAE"] for r in hsub])), 4),
                "homodimer_iptm_max": round(float(np.max([r["homodimer_ipTM"] for r in hsub])), 4),
                "homodimer_pass_all": all(bool(r["homodimer_pass"]) for r in hsub),
                "f994_n624_ov_mean": n624_ov,
                "f994_n624_g_ip_mean": n624_g,
                "f994_n624_m1_g45_mean": round(float(np.mean([r["m1_n624_c45"] for r in fn])), 1),
                "f994_n624_m2_s4_mean": round(float(np.mean([r["m2_s4_c45"] for r in fn])), 1),
                "f994_n624_m2_s5_mean": round(float(np.mean([r["m2_s5_c45"] for r in fn])), 1),
                "f994_n624_ctld_max": int(max(r["ctld_c45"] for r in fn)),
                "f994_n624_clash22_max": int(max(r["clash_22A"] for r in fn)),
                "f994_n624_stereo_ok_cnt": int(sum(int(r["core_contacted_stereo_ok"]) for r in fn)),
                "f994_bare_ov_mean": bare_ov,
                "delta_ov_n624_minus_bare": round(n624_ov - bare_ov, 4),
                "delta_g_ip_minus_bare": round(n624_g - bare_ov, 4),
                "sequence": c["sequence"],
            }
        )

    completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0_all, 1),
        "target_n_msa_part1b": target_n_msa,
        "seeds": list(PROBE_SEEDS),
        "a2_d_nc_A": A2_D_NC_A,
        "m2_099_d_nc_A": M2_099_D_NC_A,
        "control_a_summary": ctl_a_summary,
        "part1b_summary": part1b_summary,
        "control_a_rows": control_a_rows,
        "apo_rows": apo_rows,
        "homodimer_rows": hd_rows,
        "full994_rows": f994_rows,
    }
    (args.run_dir / "wave12_move1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    tsv_cols = [
        "construct_id", "architecture", "length", "linkers", "hygiene_000",
        "apo_plddt_min", "apo_plddt_m1_min", "apo_plddt_m2_min", "apo_intra_c45_max",
        "homodimer_ipsae_max", "homodimer_iptm_max", "homodimer_pass_all",
        "f994_n624_ov_mean", "f994_n624_g_ip_mean", "f994_n624_m1_g45_mean",
        "f994_n624_m2_s4_mean", "f994_n624_m2_s5_mean", "f994_n624_ctld_max",
        "f994_n624_clash22_max", "f994_n624_stereo_ok_cnt", "f994_bare_ov_mean",
        "delta_ov_n624_minus_bare", "delta_g_ip_minus_bare", "sequence",
    ]
    with (args.run_dir / "wave12_move1_summary.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=tsv_cols, delimiter="\t")
        w.writeheader()
        for row in part1b_summary:
            w.writerow({k: row[k] for k in tsv_cols})

    (args.run_dir / ".done_wave12_move1_a2_di_probe").write_text(completed_utc + "\n", encoding="utf-8")
    print(
        "WAVE12_MOVE1_DONE",
        json.dumps({"elapsed_s": summary["elapsed_s"], "control_a": ctl_a_summary}, indent=2),
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Move 1: Control A + A2_step26 x 099_R2 DI/Linear Probe.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=Path(b1.DEFAULT_FULL_BARE_CIF))
    ap.add_argument("--full-bare-json", type=Path, default=Path(b1.DEFAULT_FULL_BARE_JSON))
    ap.add_argument("--baseline-json", type=Path, default=DEFAULT_BASELINE_FINAL_VAL)
    ap.add_argument("--jax-cache-dir", type=str, default=str(b1.DEFAULT_JAX_CACHE))
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")

    if args.dry_check:
        rep = run_dry_check(
            full_bare_cif=args.full_bare_cif,
            full_bare_json=args.full_bare_json,
            baseline_json=args.baseline_json,
        )
        print(json.dumps(rep, indent=2))
        return 0

    run_probe(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
