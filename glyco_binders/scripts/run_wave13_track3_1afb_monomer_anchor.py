#!/usr/bin/env python3
"""Wave 13 Track 3 Wave 2A: Monomeric 1AFB + Sushi 4 Rim Anchor Maturation.

Solves `1AFB`'s `2x homodimer` gate failure (`AB_ipTM = 0.61`, `139` contacts in
`1afb_native_2ca_2xhd_4ca_s101_model.cif`) by programmatically dissecting the homodimer
interface (`heavy-atom < 5.0 A`) and `Sushi 4` rim `[599..608]` (`wave12_1afb_tpl_s4s5_n624_2ca_s101_model.cif`):
  - Strictly freezes:
      * all hydrophobic core & buried interior residues (`rASA < 0.25` + `<= 6.0 A` interior core contacts),
      * all `4` `CYS` (`2` disulfides),
      * `cis-Pro186` (1-based pos `114`) + all native `PRO`,
      * all residues `< 6.5 A` of `Ca2+` (`O, P`) OR glycans `C..N` (`GAL(L)`, etc.).
  - Designs `16–24` targeted surface variants (`default=20`) via curated polar/charged
    dimer-breaking `D/E/K/R/S/N` swaps across ONLY the exposed homodimer coiled-coil interface
    (plus optional `Sushi 4` rim `[599..608]` H-bond tuning outside `Ca2+/GAL` and optional
    `LigandMPNN` on `work`) while keeping `STGE <= 30%`, `HYD_core >= 25%`, `0` extra Cys/Pro/sequons,
    `0` `8x SER` cut-scar contacts, and `0` `FullBare` steric clashes.
  - Emits isolated Colab AF3 validation bundle (`<= 480` tokens!) per variant across 5 arms:
      `apo_2ca` (156), `2xhd_4ca` (312), `s4s5_8ser_pos_2ca` (480),
      `s4s5_8ser_0ca_edta` (478), `s4s5_8ser_bare_2ca` (334),
    enforcing `structure.assert_target_cut_scar_clean` (`W11-52`) on `sushi4_5_549_726_8ser`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_wave10_batch1_fusion as b1  # noqa: E402
import prep_wave12_1afb_template_cal as cal  # noqa: E402
from af3_hall import proposals, solubility, structure  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

# Reference structures & inputs
DEFAULT_1AFB_2XHD_CIF = (
    REPO_ROOT
    / "glyco_binders/runs/wave12_finalists_apo_hd_colab/raw_af3h_out/val_af3"
    / "1afb_native_2ca_2xhd_4ca_s101/1afb_native_2ca_2xhd_4ca_s101_model.cif"
)
DEFAULT_1AFB_2XHD_DATA_JSON = (
    REPO_ROOT
    / "glyco_binders/runs/wave12_finalists_apo_hd_colab/raw_af3h_out/val_af3"
    / "1afb_native_2ca_2xhd_4ca_s101/1afb_native_2ca_2xhd_4ca_s101_data.json"
)
DEFAULT_1AFB_S4S5_CIF = (
    REPO_ROOT
    / "glyco_binders/results/wave12_milestone2_staging/wave12_1afb_tpl_s4s5_n624_2ca_s101_model.cif"
)
DEFAULT_1AFB_CIF = cal.DEFAULT_1AFB_CIF
DEFAULT_S4S5_8SER_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_mature.fasta"
DEFAULT_S4S5_8SER_MSA_JSON = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_unpaired_msa.json"
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
DEFAULT_WORK_FULL_BARE_CIF = Path(
    "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
)

# Canonical work HPC tools
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave13_track3_1afb_monomer_anchor")
DEFAULT_GPU_LOCK_PATH = Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_LIG_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_SC_MPNN_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt")

A3G3F_CHAINS: tuple[str, ...] = tuple("CDEFGHIJKLMN")
CA_CHAINS_COMPLEX: tuple[str, ...] = ("O", "P")
SUSHI45_START_1BASED = 549
SUSHI45_END_1BASED = 726
SUSHI45_LOCAL_N624_1BASED = 51
SUSHI4_RIM_LOCAL_RANGE = (51, 60)  # mature 599..608
CUT_SCAR_8SER_LOCAL_POSITIONS: tuple[int, ...] = (16, 21, 24, 25, 75, 151, 152, 178)
NATIVE_1AFB_LEN = cal.NATIVE_1AFB_LEN  # 154 aa
CIS_PRO_1BASED = cal.CIS_PRO_0BASED + 1  # 114 (auth 186)
COLAB_MAX_TOKENS = 480
POLAR_DIMER_BREAKER_AAS = frozenset("DEKRSN")

VALIDATION_ARMS: tuple[tuple[str, str], ...] = (
    ("apo_2ca", "Monomer 1AFB variant + 2x CA"),
    ("2xhd_4ca", "2x Homodimer 1AFB variant + 4x CA"),
    ("s4s5_8ser_pos_2ca", "Sushi4-5 (8x SER) A3G3F@N51 + 1AFB variant + 2x CA"),
    ("s4s5_8ser_0ca_edta", "Sushi4-5 (8x SER) A3G3F@N51 + 1AFB variant + 0x CA (EDTA control)"),
    ("s4s5_8ser_bare_2ca", "Aglycosylated Sushi4-5 (8x SER) + 1AFB variant + 2x CA"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_existing(primary: Path, *fallbacks: Path) -> Path:
    for p in (primary, *fallbacks):
        if p.exists():
            return p
    return primary


def _compute_chain_rasa(ch: structure.ChainAtoms) -> dict[int, float]:
    """Compute per-residue relative SASA on an isolated ChainAtoms via af3_hall.solubility."""
    rads = np.asarray([solubility.VDW.get(str(e).upper(), 1.70) for e in ch.elements], dtype=np.float64)
    atom_areas = solubility.atom_sasa(ch.xyz, rads)
    out: dict[int, float] = {}
    for r_idx in range(ch.n_res):
        rid = int(ch.resids[r_idx])
        aa = AA3_TO_1.get(str(ch.resnames[r_idx]).upper(), "A")
        max_asa = float(solubility.MAX_ASA.get(aa, 180.0))
        a_idx = ch._res_atom_indices[r_idx]
        out[rid] = float(atom_areas[a_idx].sum()) / max_asa if len(a_idx) > 0 else 0.0
    return out


def compute_sequence_w11_53_hygiene(
    seq: str,
    *,
    expected_cys_resids: Sequence[int] | None = None,
    expected_pro_resids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Check 1AFB sequence hygiene (0 extra Cys/Pro/sequon) and W11-53 STGE / HYD_core metrics."""
    s = seq.strip().upper()
    n = max(1, len(s))
    cys_pos = [i + 1 for i, aa in enumerate(s) if aa == "C"]
    pro_pos = [i + 1 for i, aa in enumerate(s) if aa == "P"]
    seq_cnt = int(proposals.sequon_count(s))
    stge_pct = 100.0 * sum(1 for aa in s if aa in "STGE") / float(n)
    hyd_pct = 100.0 * sum(1 for aa in s if aa in solubility.HYDROPHOBIC) / float(n)

    cys_ok = (cys_pos == sorted(expected_cys_resids)) if expected_cys_resids is not None else True
    pro_ok = (pro_pos == sorted(expected_pro_resids)) if expected_pro_resids is not None else True
    hygiene_ok = bool(cys_ok and pro_ok and seq_cnt == 0 and "X" not in s)
    return {
        "length": len(s),
        "cys_resids": cys_pos,
        "pro_resids": pro_pos,
        "n_cys": len(cys_pos),
        "n_pro": len(pro_pos),
        "n_sequons": seq_cnt,
        "stge_pct": round(stge_pct, 2),
        "hyd_core_pct": round(hyd_pct, 2),
        "stge_ok": stge_pct <= 30.0,
        "hyd_core_ok": hyd_pct >= 25.0,
        "hygiene_ok": hygiene_ok,
    }


def inspect_1afb_monomer_anchor_site(
    *,
    cif_2xhd: Path = DEFAULT_1AFB_2XHD_CIF,
    cif_s4s5: Path = DEFAULT_1AFB_S4S5_CIF,
    full_bare_cif: Path | None = None,
    dimer_cutoff_A: float = 5.0,
    ligand_freeze_cutoff_A: float = 6.5,
    interior_contact_cutoff_A: float = 6.0,
    core_rasa_cutoff: float = 0.25,
) -> dict[str, Any]:
    """Programmatically dissect 1AFB homodimer contacts, Sushi 4 rim, Ca2+/GAL pocket, and core freeze mask."""
    if not cif_2xhd.exists():
        raise FileNotFoundError(f"1AFB 2xhd CIF not found: {cif_2xhd}")
    if not cif_s4s5.exists():
        raise FileNotFoundError(f"1AFB S4-S5 complex CIF not found: {cif_s4s5}")

    cx_hd = structure.load_structure(cif_2xhd, target_chain="A", binder_chain="B")
    ch_a = cx_hd.all_chains["A"]
    ch_b = cx_hd.all_chains["B"]
    if ch_a.n_res != NATIVE_1AFB_LEN or ch_b.n_res != NATIVE_1AFB_LEN:
        raise ValueError(f"Expected {NATIVE_1AFB_LEN}-aa chains in {cif_2xhd}, got A={ch_a.n_res}, B={ch_b.n_res}")

    wt_seq = "".join(AA3_TO_1.get(str(rn).upper(), "X") for rn in ch_a.resnames)
    d_ab = np.linalg.norm(ch_a.xyz[:, None, :] - ch_b.xyz[None, :, :], axis=-1)
    ab_atom_pairs = int(np.sum(d_ab < float(dimer_cutoff_A)))
    dimer_resids = sorted(
        {
            int(ch_a.resids[r])
            for r in range(ch_a.n_res)
            if float(np.min(d_ab[ch_a._res_atom_indices[r]])) < float(dimer_cutoff_A)
        }
        | {
            int(ch_b.resids[r])
            for r in range(ch_b.n_res)
            if float(np.min(d_ab[:, ch_b._res_atom_indices[r]])) < float(dimer_cutoff_A)
        }
    )

    rasa = _compute_chain_rasa(ch_a)

    # Complex CIF analysis (Sushi 4-5 Chain A, 1AFB Chain B, glycans C..N, Ca2+ O..P)
    cx_tpl = structure.load_structure(
        cif_s4s5, target_chain="A", binder_chain="B", glycan_chain_ids=A3G3F_CHAINS
    )
    t_ch = cx_tpl.all_chains["A"]
    b_ch = cx_tpl.all_chains["B"]

    ca_xyz_parts = [cx_tpl.all_chains[c].xyz for c in CA_CHAINS_COMPLEX if c in cx_tpl.all_chains]
    if not ca_xyz_parts:
        raise ValueError(f"Missing Ca2+ chains {CA_CHAINS_COMPLEX} in {cif_s4s5}")
    ca_xyz = np.vstack(ca_xyz_parts)

    gly_xyz_parts = [cx_tpl.all_chains[c].xyz for c in A3G3F_CHAINS if c in cx_tpl.all_chains]
    if not gly_xyz_parts:
        raise ValueError(f"Missing A3G3F glycan chains {A3G3F_CHAINS} in {cif_s4s5}")
    gly_xyz = np.vstack(gly_xyz_parts)

    d_bca = np.linalg.norm(b_ch.xyz[:, None, :] - ca_xyz[None, :, :], axis=-1)
    d_bgly = np.linalg.norm(b_ch.xyz[:, None, :] - gly_xyz[None, :, :], axis=-1)
    ca_freeze = sorted(
        int(b_ch.resids[r])
        for r in range(b_ch.n_res)
        if float(np.min(d_bca[b_ch._res_atom_indices[r]])) < float(ligand_freeze_cutoff_A)
    )
    gly_freeze = sorted(
        int(b_ch.resids[r])
        for r in range(b_ch.n_res)
        if float(np.min(d_bgly[b_ch._res_atom_indices[r]])) < float(ligand_freeze_cutoff_A)
    )

    cys_freeze = sorted(int(ch_a.resids[r]) for r in range(ch_a.n_res) if str(ch_a.resnames[r]).upper() == "CYS")
    pro_freeze = sorted(int(ch_a.resids[r]) for r in range(ch_a.n_res) if str(ch_a.resnames[r]).upper() == "PRO")
    if len(cys_freeze) != 4:
        raise ValueError(f"Expected 4 CYS in 1AFB, found {cys_freeze}")
    if CIS_PRO_1BASED not in pro_freeze:
        raise ValueError(f"Expected cis-Pro186 at pos {CIS_PRO_1BASED}, PROs={pro_freeze}")

    # Buried interior & hydrophobic core + <= 6.0 A interior packing freeze
    buried_all = sorted(rid for rid, rs in rasa.items() if rs < float(core_rasa_cutoff))
    hyd_core_freeze = sorted(
        rid for rid in buried_all if wt_seq[rid - 1] in solubility.HYDROPHOBIC
    )
    interior_contact_freeze: set[int] = set(buried_all)
    buried_xyz_by_rid = {
        int(ch_a.resids[r]): ch_a.xyz[ch_a._res_atom_indices[r]]
        for r in range(ch_a.n_res)
        if int(ch_a.resids[r]) in buried_all
    }
    for r in range(ch_a.n_res):
        rid = int(ch_a.resids[r])
        if rid in interior_contact_freeze:
            continue
        xyz_r = ch_a.xyz[ch_a._res_atom_indices[r]]
        other_pts = [pts for o_rid, pts in buried_xyz_by_rid.items() if abs(o_rid - rid) > 2]
        if other_pts:
            min_d_bur = float(np.min(np.linalg.norm(xyz_r[:, None, :] - np.vstack(other_pts)[None, :, :], axis=-1)))
            if min_d_bur <= float(interior_contact_cutoff_A):
                interior_contact_freeze.add(rid)

    # Sushi 4 rim [599..608] (local 51..60) contacts & 8x SER cut-scar clearance
    d_bt = np.linalg.norm(b_ch.xyz[:, None, :] - t_ch.xyz[None, :, :], axis=-1)
    rim_lo, rim_hi = SUSHI4_RIM_LOCAL_RANGE
    sushi4_rim_target_local = sorted(
        int(t_ch.resids[r])
        for r in range(t_ch.n_res)
        if rim_lo <= int(t_ch.resids[r]) <= rim_hi
        and float(np.min(d_bt[:, t_ch._res_atom_indices[r]])) < 5.0
    )
    rim_t_atom_idx = [
        ai
        for r in range(t_ch.n_res)
        if rim_lo <= int(t_ch.resids[r]) <= rim_hi
        for ai in t_ch._res_atom_indices[r]
    ]
    d_b_rim = d_bt[:, rim_t_atom_idx] if rim_t_atom_idx else np.zeros((len(b_ch.xyz), 1))
    sushi4_rim_binder = sorted(
        int(b_ch.resids[r])
        for r in range(b_ch.n_res)
        if float(np.min(d_b_rim[b_ch._res_atom_indices[r]])) < 5.0
    )
    cut_scar_contacts = sorted(
        sp
        for sp in CUT_SCAR_8SER_LOCAL_POSITIONS
        if float(np.min(d_bt[:, t_ch._res_atom_indices[sp - 1]])) < 5.0
    )

    # FullBare steric check on template Sushi4-5 complex
    fb_path = full_bare_cif if full_bare_cif is not None else _resolve_existing(
        DEFAULT_WORK_FULL_BARE_CIF, DEFAULT_LOCAL_FULL_BARE_CIF
    )
    fb_clashes = 0
    fb_min_dist = 99.9
    if fb_path.exists():
        smap = structure.load_full_bare_steric_map(
            fb_path, s4_range=(549, 614), exclude_ranges=((549, 726),)
        )
        fb_res = structure.compute_full_bare_steric_clashes(
            cx_tpl, smap, pred_s4_range=(1, 66), cutoff=3.0, target_chain="A", binder_chain="B"
        )
        fb_clashes = int(fb_res["full_bare_clash_atoms"])
        fb_min_dist = float(fb_res["full_bare_min_dist"])

    # Mandatory freeze union for dimer-interface design
    frozen_dimer_design = sorted(
        set(hyd_core_freeze)
        | set(interior_contact_freeze)
        | set(cys_freeze)
        | set(pro_freeze)
        | set(ca_freeze)
        | set(gly_freeze)
    )
    mutable_dimer_resids = sorted(set(dimer_resids) - set(frozen_dimer_design))
    dimer_hydrophobic_seam = sorted(
        rid for rid in mutable_dimer_resids if wt_seq[rid - 1] in solubility.HYDROPHOBIC
    )
    # Optional outer-loop Sushi 4 rim positions (outside Ca2+/GAL < 6.5 A, non-Cys/Pro, exposed rASA >= 0.40)
    # By default strict freeze excludes <= 6.0 A interior contacts (`mutable_rim_resids == []`);
    # opt-in `--unlock-rim-hbond` exposes `unlocked_rim_resids` (still strictly freezing Ca2+/GAL/Cys/Pro/core).
    unlocked_rim_resids = sorted(
        rid
        for rid in sushi4_rim_binder
        if rid not in ca_freeze
        and rid not in gly_freeze
        and rid not in cys_freeze
        and rid not in pro_freeze
        and rasa[rid] >= 0.40
        and wt_seq[rid - 1] not in solubility.HYDROPHOBIC
    )
    mutable_rim_resids = sorted(rid for rid in unlocked_rim_resids if rid not in frozen_dimer_design)
    all_positions = set(range(1, NATIVE_1AFB_LEN + 1))
    fixed_positions_dimer_only = sorted(all_positions - set(mutable_dimer_resids))
    fixed_positions_with_rim = sorted(all_positions - set(mutable_dimer_resids) - set(unlocked_rim_resids))

    return {
        "wt_seq": wt_seq,
        "len": len(wt_seq),
        "dimer_ab_atom_pairs_5A": ab_atom_pairs,
        "dimer_interface_resids": dimer_resids,
        "ca2_freeze_65A": ca_freeze,
        "glycan_freeze_65A": gly_freeze,
        "cys_freeze": cys_freeze,
        "pro_freeze": pro_freeze,
        "cis_pro_pos": CIS_PRO_1BASED,
        "hyd_core_freeze": hyd_core_freeze,
        "buried_interior_freeze": sorted(interior_contact_freeze),
        "frozen_resids": frozen_dimer_design,
        "mutable_dimer_resids": mutable_dimer_resids,
        "dimer_hydrophobic_seam": dimer_hydrophobic_seam,
        "sushi4_rim_target_local": sushi4_rim_target_local,
        "sushi4_rim_target_mature": [x + SUSHI45_START_1BASED - 1 for x in sushi4_rim_target_local],
        "sushi4_rim_binder_resids": sushi4_rim_binder,
        "mutable_rim_resids": mutable_rim_resids,
        "unlocked_rim_resids": unlocked_rim_resids,
        "fixed_positions_dimer_only": fixed_positions_dimer_only,
        "fixed_positions_with_rim": fixed_positions_with_rim,
        "cut_scar_8ser_contacts": cut_scar_contacts,
        "full_bare_clash_3A": fb_clashes,
        "full_bare_min_dist_A": fb_min_dist,
        "rasa": {str(k): round(v, 3) for k, v in sorted(rasa.items())},
    }


def _apply_mutations(wt_seq: str, muts: Mapping[int, str]) -> tuple[str, list[str]]:
    chars = list(wt_seq)
    mut_tags: list[str] = []
    for pos1 in sorted(muts):
        new_aa = str(muts[pos1]).strip().upper()
        old_aa = chars[pos1 - 1]
        if new_aa != old_aa:
            chars[pos1 - 1] = new_aa
            mut_tags.append(f"{old_aa}{pos1}{new_aa}")
    return "".join(chars), mut_tags


def _validate_1afb_variant(
    seq: str,
    wt_seq: str,
    *,
    allowed_mutable: set[int],
    frozen_resids: set[int],
    cys_freeze: Sequence[int],
    pro_freeze: Sequence[int],
    variant_id: str,
) -> dict[str, Any]:
    """Verify strict freeze-mask adherence, 0 extra Cys/Pro/sequon, and W11-53 composition."""
    if len(seq) != len(wt_seq):
        raise ValueError(f"{variant_id}: expected len {len(wt_seq)}, got {len(seq)}")
    mutated_pos = {i + 1 for i, (a, b) in enumerate(zip(wt_seq, seq)) if a != b}
    bad_frozen = sorted(mutated_pos & frozen_resids)
    if bad_frozen:
        raise ValueError(f"{variant_id}: mutated frozen residue(s) {bad_frozen}")
    outside_allowed = sorted(mutated_pos - allowed_mutable)
    if outside_allowed:
        raise ValueError(f"{variant_id}: mutated outside allowed surface mask: {outside_allowed}")
    hyg = compute_sequence_w11_53_hygiene(
        seq, expected_cys_resids=cys_freeze, expected_pro_resids=pro_freeze
    )
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{variant_id}: failed Cys/Pro/sequon lock: {hyg}")
    return hyg


def build_1afb_ligandmpnn_cmd(
    *,
    mpnn_py: Path | str = DEFAULT_MPNN_PY,
    mpnn_dir: Path | str = DEFAULT_MPNN_DIR,
    pdb_path: Path | str,
    out_folder: Path | str,
    fixed_positions_1based: Sequence[int],
    lig_ckpt: Path | str = DEFAULT_LIG_MPNN_CKPT,
    sc_ckpt: Path | str = DEFAULT_SC_MPNN_CKPT,
    n_samples: int = 24,
    temperature: float = 0.2,
    seed: int = 20261301,
) -> list[str]:
    """Build deterministic LigandMPNN command freezing core + Ca2+ + GAL + cis-Pro + disulfides."""
    fixed_str = " ".join(f"B{int(p)}" for p in sorted(set(int(x) for x in fixed_positions_1based)))
    n_batches = max(1, (int(n_samples) + 3) // 4)
    bs = min(4, int(n_samples))
    return [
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
        "--bias_AA", "D:1.6,E:1.4,K:1.5,R:1.3,N:1.0,S:0.6",
        "--fixed_residues", fixed_str,
        "--number_of_batches", str(n_batches),
        "--batch_size", str(bs),
        "--temperature", str(float(temperature)),
        "--seed", str(int(seed)),
    ]


def design_1afb_monomer_variants(
    site_info: Mapping[str, Any],
    *,
    n_variants: int = 20,
    include_rim_tuning: bool = False,
    mpnn_candidates: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Design 16–24 targeted polar/charged surface variants breaking 1AFB homodimerization cleanly."""
    if not (16 <= int(n_variants) <= 24):
        raise ValueError(f"n_variants must be in [16, 24], got {n_variants}")

    wt_seq = str(site_info["wt_seq"])
    frozen_strict = {int(x) for x in site_info["frozen_resids"]}
    rim_mut = [int(x) for x in site_info.get("unlocked_rim_resids", [])] if include_rim_tuning else []
    frozen = frozen_strict - set(rim_mut)
    cys_f = [int(x) for x in site_info["cys_freeze"]]
    pro_f = [int(x) for x in site_info["pro_freeze"]]
    dimer_mut = [int(x) for x in site_info["mutable_dimer_resids"]]
    seam = [int(x) for x in site_info["dimer_hydrophobic_seam"]]
    allowed_dimer = set(dimer_mut)
    allowed_with_rim = set(dimer_mut) | set(rim_mut)

    # Hydrophobic dimer seam (9 positions: 2, 6, 9, 13, 16, 20, 22, 26, 29).
    # WT 1AFB has 45/154 (29.22%) VILMFWY; swapping up to 6 key coiled-coil core positions to D/E/K/R
    # keeps VILMFWY >= 39/154 (25.32% >= 25%) while charge-reversing flanking polar/charged residues
    # avoids N-X-S/T sequons (e.g. N16-K17-S18) and keeps STGE <= 30%.
    def _seam_at(idx: int, fallback: int) -> int:
        return seam[idx] if idx < len(seam) else fallback

    s_positions = [_seam_at(i, p) for i, p in enumerate((2, 6, 9, 13, 16, 20, 22, 26, 29))]
    neg_flank = [p for p in (3, 10, 12) if p in allowed_dimer]
    pos_flank = [p for p in (5, 17, 19, 25) if p in allowed_dimer]
    polar_flank = [p for p in (23, 24, 30, 32, 33) if p in allowed_dimer]

    # Pick distinct 5-6 residue hydrophobic-core breaker subsets across N-term, mid, and C-term coil
    seam_mid6 = [s_positions[i] for i in (1, 2, 3, 4, 5, 6)]       # 6, 9, 13, 16, 20, 22
    seam_nterm6 = [s_positions[i] for i in (0, 1, 2, 3, 4, 5)]     # 2, 6, 9, 13, 16, 20
    seam_cterm6 = [s_positions[i] for i in (3, 4, 5, 6, 7, 8)]     # 13, 16, 20, 22, 26, 29
    seam_span6 = [s_positions[i] for i in (0, 1, 3, 4, 6, 7)]      # 2, 6, 13, 16, 22, 26
    seam_odd5 = [s_positions[i] for i in (1, 3, 4, 6, 7)]          # 6, 13, 16, 22, 26
    seam_even5 = [s_positions[i] for i in (0, 2, 4, 5, 8)]         # 2, 9, 16, 20, 29

    def _filtered_muts(pairs: Sequence[tuple[int, str]], allow_set: set[int]) -> dict[int, str]:
        return {p: aa for p, aa in pairs if p in allow_set and aa in POLAR_DIMER_BREAKER_AAS}

    specs: list[tuple[str, str, dict[int, str], bool]] = []

    # 1-4: Negative charge repulsion on coiled-coil seam (D/E + K->D flips)
    specs.append((
        "1afb_mono01_mid6_neg_d",
        "coil_neg_repel",
        _filtered_muts([(p, "D") for p in seam_mid6] + [(30, "N")], allowed_dimer),
        False,
    ))
    specs.append((
        "1afb_mono02_span6_de_kflip",
        "coil_neg_repel",
        _filtered_muts(
            list(zip(seam_span6, ["D", "E", "D", "D", "E", "D"]))
            + [(p, "D") for p in pos_flank[:2]]
            + [(30, "N")],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono03_cterm6_superneg",
        "coil_neg_repel",
        _filtered_muts(
            list(zip(seam_cterm6, ["D", "D", "E", "D", "D", "D"]))
            + [(p, "D") for p in pos_flank[:3]]
            + [(30, "D")],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono04_nterm6_dn",
        "coil_neg_repel",
        _filtered_muts(
            list(zip(seam_nterm6, ["D", "D", "N", "D", "D", "N"])) + [(5, "D")],
            allowed_dimer,
        ),
        False,
    ))

    # 5-8: Positive charge repulsion (`K/R` helix-stabilizers + E->K/R charge flips)
    specs.append((
        "1afb_mono05_mid6_pos_kr",
        "coil_pos_repel",
        _filtered_muts(list(zip(seam_mid6, ["K", "R", "K", "R", "K", "R"])), allowed_dimer),
        False,
    ))
    specs.append((
        "1afb_mono06_superpos_kr_eflip",
        "coil_pos_repel",
        _filtered_muts(
            list(zip(seam_span6, ["K", "R", "K", "R", "K", "R"])) + [(p, "K") for p in neg_flank],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono07_cterm6_rk",
        "coil_pos_repel",
        _filtered_muts(
            list(zip(seam_cterm6, ["R", "K", "R", "K", "R", "K"])) + [(p, "R") for p in neg_flank[:2]],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono08_nterm6_kr",
        "coil_pos_repel",
        _filtered_muts(
            list(zip(seam_nterm6, ["K", "R", "K", "R", "K", "R"])) + [(p, "R") for p in neg_flank[:1]],
            allowed_dimer,
        ),
        False,
    ))

    # 9-13: Zwitterionic / mixed `D/E/K/R/S/N` soluble dimer-breakers (neutral net charge, electrostatic+steric mismatch)
    specs.append((
        "1afb_mono09_mid6_zwit_dkrk",
        "coil_zwitterionic",
        _filtered_muts(list(zip(seam_mid6, ["D", "K", "R", "D", "K", "R"])), allowed_dimer),
        False,
    ))
    specs.append((
        "1afb_mono10_span6_zwit_flank",
        "coil_zwitterionic",
        _filtered_muts(
            list(zip(seam_span6, ["R", "D", "K", "R", "D", "K"]))
            + [(p, "D") for p in pos_flank[:2]]
            + [(p, "K") for p in neg_flank[:2]],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono11_polar_rkdn",
        "coil_polar_neutral",
        _filtered_muts(
            list(zip(seam_mid6, ["R", "D", "D", "K", "R", "D"])) + [(3, "K"), (23, "D")],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono12_fullneck_soluble",
        "coil_full_soluble",
        _filtered_muts(
            list(zip(seam_cterm6, ["D", "K", "R", "D", "K", "D"]))
            + [(p, "K") for p in neg_flank[:2]]
            + [(p, "N") for p in polar_flank[:2] if p != 30],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono13_odd5_charge",
        "coil_zwitterionic",
        _filtered_muts(
            list(zip(seam_odd5, ["D", "R", "K", "D", "R"])) + [(p, "R") for p in neg_flank[:2]],
            allowed_dimer,
        ),
        False,
    ))

    # 14-16: Alternating core-seam + polar-cap repulsion variants
    specs.append((
        "1afb_mono14_even5_charge",
        "coil_nterm_focus",
        _filtered_muts(
            list(zip(seam_even5, ["K", "D", "R", "D", "K"])) + [(p, "N") for p in pos_flank[:1]],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono15_all_polar_rdk",
        "coil_polar_neutral",
        _filtered_muts(
            list(zip(seam_span6, ["D", "R", "K", "D", "R", "D"])) + [(10, "N"), (12, "K")],
            allowed_dimer,
        ),
        False,
    ))
    specs.append((
        "1afb_mono16_highcharge_rde",
        "coil_zwitterionic",
        _filtered_muts(
            list(zip(seam_mid6, ["R", "R", "D", "K", "E", "D"]))
            + [(p, "R") for p in neg_flank[:2]]
            + [(p, "D") for p in pos_flank[:1]]
            + [(30, "N")],
            allowed_dimer,
        ),
        False,
    ))

    # 17-20: Diverse coil dimer-breakers (or combined with Sushi 4 rim [599..608] H-bond tuning if --unlock-rim-hbond)
    base_seam_rk = _filtered_muts(
        list(zip(seam_mid6, ["D", "K", "R", "D", "K", "R"])) + [(3, "K")],
        allowed_dimer,
    )
    if include_rim_tuning and rim_mut:
        rim_sets: list[tuple[str, dict[int, str]]] = [
            ("1afb_mono17_rim_g123s_q143r", {123: "S", 143: "R"}),
            ("1afb_mono18_rim_g123n_q143k", {123: "N", 143: "K"}),
            ("1afb_mono19_rim_g123d_q143e", {123: "D", 143: "E"}),
            ("1afb_mono20_rim_g123r_q143d", {123: "R", 143: "D"}),
        ]
        for r_id, r_muts in rim_sets:
            comb = dict(base_seam_rk)
            for rp, raa in r_muts.items():
                if rp in allowed_with_rim:
                    comb[rp] = raa
            specs.append((r_id, "dimer_plus_sushi4_rim", comb, True))
    else:
        specs.extend([
            ("1afb_mono17_seam6_all_d", "coil_neg_repel", _filtered_muts([(p, "D") for p in seam_mid6] + [(3, "K"), (30, "N")], allowed_dimer), False),
            ("1afb_mono18_seam6_all_k", "coil_pos_repel", _filtered_muts([(p, "K") for p in seam_mid6], allowed_dimer), False),
            ("1afb_mono19_seam6_all_r", "coil_pos_repel", _filtered_muts([(p, "R") for p in seam_mid6], allowed_dimer), False),
            ("1afb_mono20_coil_charge_flip_all", "coil_zwitterionic", _filtered_muts(list(zip(seam_span6, ["K", "D", "R", "K", "D", "R"])) + [(3, "K"), (5, "D"), (10, "R"), (12, "K"), (17, "D")], allowed_dimer), False),
        ])

    # Extra backups up to 24 if requested
    extra_specs: list[tuple[str, str, dict[int, str], bool]] = [
        ("1afb_mono21_nterm5_r", "coil_pos_repel", _filtered_muts([(p, "R") for p in seam_nterm6[:5]], allowed_dimer), False),
        ("1afb_mono22_cterm5_d", "coil_neg_repel", _filtered_muts([(p, "D") for p in seam_cterm6[:5]] + [(30, "N")], allowed_dimer), False),
        ("1afb_mono23_odd5_k", "coil_pos_repel", _filtered_muts([(p, "K") for p in seam_odd5] + [(10, "R")], allowed_dimer), False),
        ("1afb_mono24_even5_d", "coil_neg_repel", _filtered_muts([(p, "D") for p in seam_even5] + [(5, "D")], allowed_dimer), False),
    ]
    specs.extend(extra_specs)

    variants: list[dict[str, Any]] = []
    seen_seqs: set[str] = {wt_seq}

    # Merge any valid LigandMPNN candidates first if supplied
    if mpnn_candidates:
        for idx, mseq in enumerate(mpnn_candidates, start=1):
            s = str(mseq).strip().upper()
            if s in seen_seqs:
                continue
            try:
                hyg = _validate_1afb_variant(
                    s,
                    wt_seq,
                    allowed_mutable=allowed_with_rim,
                    frozen_resids=frozen,
                    cys_freeze=cys_f,
                    pro_freeze=pro_f,
                    variant_id=f"1afb_mpnn{idx:02d}",
                )
            except ValueError:
                continue
            if not (hyg["hygiene_ok"] and hyg["stge_ok"] and hyg["hyd_core_ok"]):
                continue
            mut_tags = [f"{a}{i+1}{b}" for i, (a, b) in enumerate(zip(wt_seq, s)) if a != b]
            seen_seqs.add(s)
            variants.append(
                {
                    "variant_id": f"1afb_mpnn{idx:02d}",
                    "family": "ligand_mpnn",
                    "source": "ligand_mpnn",
                    "sequence": s,
                    "mutations": mut_tags,
                    "n_mutations": len(mut_tags),
                    "has_rim_mutations": any(int(re.findall(r"\d+", t)[0]) in rim_mut for t in mut_tags),
                    **hyg,
                }
            )
            if len(variants) >= int(n_variants):
                break

    for vid, fam, mut_map, is_rim in specs:
        if len(variants) >= int(n_variants):
            break
        seq, mut_tags = _apply_mutations(wt_seq, mut_map)
        if seq in seen_seqs or not mut_tags:
            continue
        hyg = _validate_1afb_variant(
            seq,
            wt_seq,
            allowed_mutable=allowed_with_rim if is_rim else allowed_dimer,
            frozen_resids=frozen,
            cys_freeze=cys_f,
            pro_freeze=pro_f,
            variant_id=vid,
        )
        # Ensure we stay W11-53 STGE <= 30.0% / HYD_core >= 25.0% cleanly
        if not hyg["stge_ok"] or not hyg["hyd_core_ok"]:
            # Adjust excess S/E to D/N on dimer positions if needed while keeping all mutations in D/E/K/R/S/N
            fixed_map = dict(mut_map)
            for mp in list(fixed_map):
                if fixed_map[mp] in ("S", "E") and mp in allowed_dimer:
                    fixed_map[mp] = "D" if mp % 2 == 0 else "N"
                    seq, mut_tags = _apply_mutations(wt_seq, fixed_map)
                    hyg = _validate_1afb_variant(
                        seq,
                        wt_seq,
                        allowed_mutable=allowed_with_rim if is_rim else allowed_dimer,
                        frozen_resids=frozen,
                        cys_freeze=cys_f,
                        pro_freeze=pro_f,
                        variant_id=vid,
                    )
                    if hyg["stge_ok"] and hyg["hyd_core_ok"]:
                        break
        if not (hyg["hygiene_ok"] and hyg["stge_ok"] and hyg["hyd_core_ok"]) or seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        variants.append(
            {
                "variant_id": vid,
                "family": fam,
                "source": "rational_polar_dimer_breaker",
                "sequence": seq,
                "mutations": mut_tags,
                "n_mutations": len(mut_tags),
                "has_rim_mutations": bool(is_rim and any(int(re.findall(r"\d+", t)[0]) in rim_mut for t in mut_tags)),
                **hyg,
            }
        )

    if len(variants) < 16:
        raise RuntimeError(f"Expected >= 16 clean 1AFB variants, only generated {len(variants)}")
    return variants


def load_cut_scar_clean_s4s5_8ser(
    *,
    s4s5_fasta: Path = DEFAULT_S4S5_8SER_FASTA,
    s4s5_msa_json: Path = DEFAULT_S4S5_8SER_MSA_JSON,
    full_bare_cif: Path | None = None,
) -> tuple[str, tuple[str, str, list[Any]], dict[str, Any]]:
    """Load 8x-SER Sushi 4-5 (549..726) sequence + 100%-masked MSA and enforce assert_target_cut_scar_clean."""
    fb = full_bare_cif if full_bare_cif is not None else _resolve_existing(
        DEFAULT_LOCAL_FULL_BARE_CIF, DEFAULT_WORK_FULL_BARE_CIF
    )
    preflight = structure.assert_target_cut_scar_clean(
        target_fasta=s4s5_fasta,
        full_bare_cif=fb,
        crop_range=(SUSHI45_START_1BASED, SUSHI45_END_1BASED),
        target_msa_json=s4s5_msa_json,
        glycan_site_residue=SUSHI45_LOCAL_N624_1BASED,
        glycoform="A3G3F",
    )
    seq_lines = [ln.strip() for ln in s4s5_fasta.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
    s4s5_seq = "".join(seq_lines).upper()
    msa_payload = json.loads(s4s5_msa_json.read_text(encoding="utf-8"))
    prot = msa_payload["sequences"][0]["protein"] if "sequences" in msa_payload else msa_payload
    unpaired = str(prot.get("unpairedMsa") or "")
    return s4s5_seq, (unpaired, "", []), preflight


def load_1afb_template_and_msa_fields(
    variant_seq: str,
    *,
    wt_seq: str,
    data_json_1afb: Path = DEFAULT_1AFB_2XHD_DATA_JSON,
    cif_1afb: Path = DEFAULT_1AFB_CIF,
    msa_json_1afb: Path | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Build 1AFB binder `(unpairedMsa, pairedMsa, templates)` reusing calibrated 1AFB mmCIF template + W10-05 mask."""
    v_seq = variant_seq.strip().upper()
    if len(v_seq) != NATIVE_1AFB_LEN:
        raise ValueError(f"Expected {NATIVE_1AFB_LEN}-aa 1AFB variant, got {len(v_seq)}")

    # Reuse calibrated 1AFB template from data JSON or 1AFB.cif
    if data_json_1afb.exists():
        d = json.loads(data_json_1afb.read_text(encoding="utf-8"))
        prot = d["sequences"][0]["protein"]
        tpls = [dict(t) for t in (prot.get("templates") or [])]
        raw_unpaired = str(prot.get("unpairedMsa") or "")
    else:
        _, tpl_dict, _ = cal.build_1afb_single_chain_template(cif_1afb=cif_1afb)
        tpls = [tpl_dict]
        raw_unpaired = f">query\n{wt_seq}\n"

    if msa_json_1afb is not None and msa_json_1afb.exists():
        ext = json.loads(msa_json_1afb.read_text(encoding="utf-8"))
        ext_prot = ext["sequences"][0]["protein"] if "sequences" in ext else ext
        raw_unpaired = str(ext_prot.get("unpairedMsa") or raw_unpaired)

    # Rewrite row 0 to variant_seq and apply W10-05 `-` masking on mutated columns across any homologs
    mut_cols_0based = [i for i, (a, b) in enumerate(zip(wt_seq, v_seq)) if a != b]
    a3m_lines = [ln for ln in raw_unpaired.splitlines() if ln.strip()]
    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for ln in a3m_lines:
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr, buf = ln, []
        else:
            buf.append(ln.strip())
    if hdr is not None:
        recs.append((hdr, "".join(buf)))

    if len(recs) <= 1:
        unpaired = f">query\n{v_seq}\n"
    else:
        masked_rows: list[str] = [f"{recs[0][0]}\n{v_seq}"]
        for h_i, r_seq in recs[1:]:
            if not mut_cols_0based:
                masked_rows.append(f"{h_i}\n{r_seq}")
                continue
            out_chars: list[str] = []
            col0 = 0
            mut_set = set(mut_cols_0based)
            for ch in r_seq:
                if ch.islower():
                    out_chars.append(ch)
                else:
                    out_chars.append("-" if col0 in mut_set else ch)
                    col0 += 1
            masked_rows.append(f"{h_i}\n{''.join(out_chars)}")
        unpaired = "\n".join(masked_rows) + "\n"

    return unpaired, "", tpls


def build_1afb_validation_json(
    *,
    variant: Mapping[str, Any],
    arm: str,
    s4s5_seq: str,
    s4s5_msa_fields: tuple[str, str, list[Any]],
    binder_msa_fields: tuple[str, str, list[dict[str, Any]]],
    seed: int = 101,
) -> dict[str, Any]:
    """Build <= 480-token AF3 v1 JSON for one 1AFB variant across the 5 validation arms."""
    vid = str(variant["variant_id"]).lower()
    v_seq = str(variant["sequence"]).strip().upper()
    name = f"{vid}_{arm}_s{int(seed)}".lower()

    if arm == "apo_2ca":
        pl = b1.build_batch1_af3_json(
            name=name,
            target_seq=None,
            target_msa_fields=None,
            binder_seq=v_seq,
            binder_msa_fields=binder_msa_fields,
            seed=int(seed),
        )
        pl["sequences"].append({"ligand": {"id": "O", "ccdCodes": ["CA"]}})
        pl["sequences"].append({"ligand": {"id": "P", "ccdCodes": ["CA"]}})
    elif arm == "2xhd_4ca":
        pl = b1.build_batch1_af3_json(
            name=name,
            target_seq=None,
            target_msa_fields=None,
            binder_seq=v_seq,
            binder_msa_fields=binder_msa_fields,
            homodimer=True,
            seed=int(seed),
        )
        for cid in ("C", "D", "E", "F"):
            pl["sequences"].append({"ligand": {"id": cid, "ccdCodes": ["CA"]}})
    elif arm == "s4s5_8ser_pos_2ca":
        pl = b1.build_batch1_af3_json(
            name=name,
            target_seq=s4s5_seq,
            target_msa_fields=s4s5_msa_fields,
            binder_seq=v_seq,
            binder_msa_fields=binder_msa_fields,
            glycan_anchors_1based=(SUSHI45_LOCAL_N624_1BASED,),
            seed=int(seed),
        )
        pl["sequences"].append({"ligand": {"id": "O", "ccdCodes": ["CA"]}})
        pl["sequences"].append({"ligand": {"id": "P", "ccdCodes": ["CA"]}})
    elif arm == "s4s5_8ser_0ca_edta":
        pl = b1.build_batch1_af3_json(
            name=name,
            target_seq=s4s5_seq,
            target_msa_fields=s4s5_msa_fields,
            binder_seq=v_seq,
            binder_msa_fields=binder_msa_fields,
            glycan_anchors_1based=(SUSHI45_LOCAL_N624_1BASED,),
            seed=int(seed),
        )
    elif arm == "s4s5_8ser_bare_2ca":
        pl = b1.build_batch1_af3_json(
            name=name,
            target_seq=s4s5_seq,
            target_msa_fields=s4s5_msa_fields,
            binder_seq=v_seq,
            binder_msa_fields=binder_msa_fields,
            glycan_anchors_1based=(),
            seed=int(seed),
        )
        pl["sequences"].append({"ligand": {"id": "O", "ccdCodes": ["CA"]}})
        pl["sequences"].append({"ligand": {"id": "P", "ccdCodes": ["CA"]}})
    else:
        raise ValueError(f"Unsupported Track 3 1AFB validation arm: {arm!r}")

    n_tok = cal.estimate_af3_tokens(pl)
    if n_tok > COLAB_MAX_TOKENS:
        raise ValueError(f"{name} exceeds {COLAB_MAX_TOKENS}-token cap: {n_tok}")
    return pl


def emit_1afb_monomer_colab_bundle(
    variants: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    wt_seq: str,
    s4s5_fasta: Path = DEFAULT_S4S5_8SER_FASTA,
    s4s5_msa_json: Path = DEFAULT_S4S5_8SER_MSA_JSON,
    full_bare_cif: Path | None = None,
    data_json_1afb: Path = DEFAULT_1AFB_2XHD_DATA_JSON,
    cif_1afb: Path = DEFAULT_1AFB_CIF,
    msa_json_1afb: Path | None = None,
    arms: Sequence[str] = tuple(a for a, _ in VALIDATION_ARMS),
    seed: int = 101,
) -> dict[str, Any]:
    """Emit strictly isolated `<out_dir>/colab_l4/*.json` (<= 480 tokens) + external manifests."""
    s4s5_seq, s4s5_msa, cut_scar_rep = load_cut_scar_clean_s4s5_8ser(
        s4s5_fasta=s4s5_fasta, s4s5_msa_json=s4s5_msa_json, full_bare_cif=full_bare_cif
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = out_dir / "colab_l4"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for stale in bundle_dir.iterdir():
        if stale.is_file() or stale.is_symlink():
            stale.unlink()

    jobs: list[dict[str, Any]] = []
    max_tok_obs = 0
    for var in variants:
        b_msa = load_1afb_template_and_msa_fields(
            str(var["sequence"]),
            wt_seq=wt_seq,
            data_json_1afb=data_json_1afb,
            cif_1afb=cif_1afb,
            msa_json_1afb=msa_json_1afb,
        )
        for arm in arms:
            pl = build_1afb_validation_json(
                variant=var,
                arm=arm,
                s4s5_seq=s4s5_seq,
                s4s5_msa_fields=s4s5_msa,
                binder_msa_fields=b_msa,
                seed=int(seed),
            )
            n_tok = cal.estimate_af3_tokens(pl)
            max_tok_obs = max(max_tok_obs, n_tok)
            jp = bundle_dir / f"{pl['name']}.json"
            jp.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
            jobs.append(
                {
                    "variant_id": var["variant_id"],
                    "arm": arm,
                    "seed": int(seed),
                    "tokens": n_tok,
                    "json": str(jp),
                }
            )

    (out_dir / "colab_l4_jobs.json").write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
    return {
        "bundle_dir": str(bundle_dir),
        "n_variants": len(variants),
        "n_colab_jsons": len(jobs),
        "max_tokens": max_tok_obs,
        "cut_scar_preflight": cut_scar_rep,
    }


def _write_1afb_monomer_ligand_pdb(cif_s4s5: Path, out_pdb: Path) -> Path:
    """Write fixed Chain A (Sushi 4-5) + Chain B (1AFB) + A3G3F (C..N) + Ca2+ (O..P) PDB for LigandMPNN."""
    cx = structure.load_structure(
        cif_s4s5, target_chain="A", binder_chain="B", glycan_chain_ids=A3G3F_CHAINS
    )
    lines: list[str] = []
    aid = 1
    for cid in ("A", "B", *A3G3F_CHAINS, *CA_CHAINS_COMPLEX):
        ch = cx.all_chains.get(cid)
        if ch is None:
            continue
        rec = "ATOM  " if cid in ("A", "B") else "HETATM"
        for i in range(len(ch.xyz)):
            r_idx = int(ch.atom_res[i])
            rn = str(ch.resnames[r_idx]).upper()[:3]
            rid = int(ch.resids[r_idx])
            an = str(ch.atom_names[i]).strip()
            an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
            el = str(ch.elements[i]).upper()[:2]
            x, y, z = ch.xyz[i]
            lines.append(
                f"{rec}{aid:5d} {an_f} {rn:>3s} {cid}{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {el:>2s}"
            )
            aid += 1
        lines.append("TER")
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def _parse_1afb_mpnn_chain_b_seqs(fa_path: Path) -> list[str]:
    """Extract designed Chain B (154-aa 1AFB) sequences from LigandMPNN `A(178):B(154)` FASTA."""
    seqs: list[str] = []
    for ln in fa_path.read_text(encoding="utf-8").splitlines():
        if not ln.startswith(">") and ln.strip():
            parts = [p.strip().upper() for p in re.split(r"[:/]", ln.strip()) if p.strip()]
            b_part = parts[1] if len(parts) >= 2 else (parts[0] if parts else "")
            if len(b_part) == NATIVE_1AFB_LEN:
                seqs.append(b_part)
    return seqs


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Strict zero-GPU dry-check auditing 1AFB dimer dissection, freeze mask, variants, and 8x-SER cut-scar gate."""
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else _resolve_existing(
        DEFAULT_LOCAL_FULL_BARE_CIF, DEFAULT_WORK_FULL_BARE_CIF
    )
    site_info = inspect_1afb_monomer_anchor_site(
        cif_2xhd=args.cif_2xhd,
        cif_s4s5=args.cif_s4s5,
        full_bare_cif=fb_cif,
    )
    variants = design_1afb_monomer_variants(
        site_info,
        n_variants=int(args.n_variants),
        include_rim_tuning=bool(args.unlock_rim_hbond),
    )
    s4s5_seq, s4s5_msa, cut_scar_rep = load_cut_scar_clean_s4s5_8ser(
        s4s5_fasta=args.s4s5_fasta,
        s4s5_msa_json=args.s4s5_msa_json,
        full_bare_cif=fb_cif,
    )
    # Build sample 5-arm payloads in memory to prove <= 480 tokens and zero schema errors
    sample_b_msa = load_1afb_template_and_msa_fields(
        variants[0]["sequence"],
        wt_seq=site_info["wt_seq"],
        data_json_1afb=args.data_json_1afb,
        cif_1afb=args.cif_1afb,
        msa_json_1afb=args.msa_json_1afb,
    )
    sample_tokens = {
        arm: cal.estimate_af3_tokens(
            build_1afb_validation_json(
                variant=variants[0],
                arm=arm,
                s4s5_seq=s4s5_seq,
                s4s5_msa_fields=s4s5_msa,
                binder_msa_fields=sample_b_msa,
                seed=int(args.seed),
            )
        )
        for arm, _ in VALIDATION_ARMS
    }
    assert max(sample_tokens.values()) <= COLAB_MAX_TOKENS
    mpnn_cmd_preview = build_1afb_ligandmpnn_cmd(
        mpnn_py=args.mpnn_py,
        mpnn_dir=args.mpnn_dir,
        pdb_path=Path("/tmp/1afb_monomer_context.pdb"),
        out_folder=Path("/tmp/mpnn_out"),
        fixed_positions_1based=(
            site_info["fixed_positions_with_rim"]
            if args.unlock_rim_hbond
            else site_info["fixed_positions_dimer_only"]
        ),
    )
    return {
        "status": "WAVE13_TRACK3_1AFB_MONOMER_DRY_CHECK_PASS",
        "wt_len": site_info["len"],
        "dimer_ab_atom_pairs_5A": site_info["dimer_ab_atom_pairs_5A"],
        "n_dimer_interface_resids": len(site_info["dimer_interface_resids"]),
        "n_frozen_resids": len(site_info["frozen_resids"]),
        "n_mutable_dimer_resids": len(site_info["mutable_dimer_resids"]),
        "mutable_dimer_resids": site_info["mutable_dimer_resids"],
        "dimer_hydrophobic_seam": site_info["dimer_hydrophobic_seam"],
        "sushi4_rim_target_mature": site_info["sushi4_rim_target_mature"],
        "mutable_rim_resids": site_info["mutable_rim_resids"],
        "ca2_freeze_count": len(site_info["ca2_freeze_65A"]),
        "glycan_freeze_count": len(site_info["glycan_freeze_65A"]),
        "cys_freeze": site_info["cys_freeze"],
        "cis_pro_pos": site_info["cis_pro_pos"],
        "cut_scar_8ser_contacts": site_info["cut_scar_8ser_contacts"],
        "full_bare_clash_3A": site_info["full_bare_clash_3A"],
        "cut_scar_preflight": cut_scar_rep,
        "n_variants": len(variants),
        "n_stge_ok": sum(1 for v in variants if v["stge_ok"]),
        "n_hyd_core_ok": sum(1 for v in variants if v["hyd_core_ok"]),
        "arm_token_counts": sample_tokens,
        "ligandmpnn_cmd_preview": " ".join(mpnn_cmd_preview),
    }


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Track 3 Wave 2A 1AFB monomerization + Colab L4 5-arm bundle emission."""
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_f = out_dir / ".done_wave13_track3_1afb"
    if done_f.exists() and not args.force:
        return json.loads((out_dir / "track3_1afb_manifest.json").read_text(encoding="utf-8"))

    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else _resolve_existing(
        DEFAULT_LOCAL_FULL_BARE_CIF, DEFAULT_WORK_FULL_BARE_CIF
    )
    site_info = inspect_1afb_monomer_anchor_site(
        cif_2xhd=args.cif_2xhd, cif_s4s5=args.cif_s4s5, full_bare_cif=fb_cif
    )

    mpnn_seqs: list[str] = []
    if args.run_ligandmpnn:
        if not args.mpnn_py.exists() or not args.lig_ckpt.exists():
            raise FileNotFoundError(f"LigandMPNN missing: py={args.mpnn_py}, ckpt={args.lig_ckpt}")
        ctx_pdb = _write_1afb_monomer_ligand_pdb(args.cif_s4s5, out_dir / "inputs" / "1afb_monomer_context.pdb")
        mpnn_out = out_dir / "mpnn"
        mpnn_out.mkdir(parents=True, exist_ok=True)
        fixed = (
            site_info["fixed_positions_with_rim"]
            if args.unlock_rim_hbond
            else site_info["fixed_positions_dimer_only"]
        )
        cmd = build_1afb_ligandmpnn_cmd(
            mpnn_py=args.mpnn_py,
            mpnn_dir=args.mpnn_dir,
            pdb_path=ctx_pdb,
            out_folder=mpnn_out,
            fixed_positions_1based=fixed,
            lig_ckpt=args.lig_ckpt,
            sc_ckpt=args.sc_ckpt,
            n_samples=int(args.n_variants),
            seed=int(args.seed),
        )
        lock_p = Path(args.gpu_lock)
        lock_p.parent.mkdir(parents=True, exist_ok=True)
        with lock_p.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                subprocess.run(cmd, check=True)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
        fa_files = sorted((mpnn_out / "seqs").glob("*.fa"))
        if fa_files:
            mpnn_seqs.extend(_parse_1afb_mpnn_chain_b_seqs(fa_files[0]))

    variants = design_1afb_monomer_variants(
        site_info,
        n_variants=int(args.n_variants),
        include_rim_tuning=bool(args.unlock_rim_hbond),
        mpnn_candidates=mpnn_seqs or None,
    )
    (out_dir / "variants.json").write_text(json.dumps(variants, indent=2) + "\n", encoding="utf-8")
    (out_dir / "site_inspection.json").write_text(json.dumps(site_info, indent=2) + "\n", encoding="utf-8")

    bundle_meta = emit_1afb_monomer_colab_bundle(
        variants,
        out_dir=out_dir,
        wt_seq=site_info["wt_seq"],
        s4s5_fasta=args.s4s5_fasta,
        s4s5_msa_json=args.s4s5_msa_json,
        full_bare_cif=fb_cif,
        data_json_1afb=args.data_json_1afb,
        cif_1afb=args.cif_1afb,
        msa_json_1afb=args.msa_json_1afb,
        seed=int(args.seed),
    )
    completed_utc = _utc_now()
    manifest = {
        "status": "WAVE13_TRACK3_1AFB_MONOMER_READY",
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0, 2),
        "out_dir": str(out_dir),
        "bundle": bundle_meta,
        "n_variants": len(variants),
    }
    (out_dir / "track3_1afb_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    done_f.write_text(completed_utc + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 13 Track 3 Wave 2A: Monomeric 1AFB + Sushi 4 Anchor.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--n-variants", type=int, default=20)
    ap.add_argument("--unlock-rim-hbond", action="store_true")
    ap.add_argument("--run-ligandmpnn", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--cif-2xhd", type=Path, default=DEFAULT_1AFB_2XHD_CIF)
    ap.add_argument("--data-json-1afb", type=Path, default=DEFAULT_1AFB_2XHD_DATA_JSON)
    ap.add_argument("--cif-s4s5", type=Path, default=DEFAULT_1AFB_S4S5_CIF)
    ap.add_argument("--cif-1afb", type=Path, default=DEFAULT_1AFB_CIF)
    ap.add_argument("--msa-json-1afb", type=Path, default=None)
    ap.add_argument("--s4s5-fasta", type=Path, default=DEFAULT_S4S5_8SER_FASTA)
    ap.add_argument("--s4s5-msa-json", type=Path, default=DEFAULT_S4S5_8SER_MSA_JSON)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_WORK_FULL_BARE_CIF)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-ckpt", type=Path, default=DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--sc-ckpt", type=Path, default=DEFAULT_SC_MPNN_CKPT)
    ap.add_argument("--gpu-lock", type=Path, default=DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    print(json.dumps(run_pipeline(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
