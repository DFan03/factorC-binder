#!/usr/bin/env python3
"""Wave 10 M1 & M2 Recovery Dry-Run Pipeline (`Order 1: A1 -> A2 -> B`).

Implements `glyco_binders/docs/WAVE10_M1_M2_RECOVERY_SPEC.md`:
  - `stage_a1`: Track A1 (`2 x 50` steps Hot-JAX `af3_hall` on `Sushi4(549..632)+N624 A3G3F`
    from `s01_m2_s345_035_sol2` & `sol1` + orthogonal AF3 validation + `s01_035_r5_ctl`).
  - `stage_a1_reglyco_cpu`: Decoupled CPU `ReGlyco` (`N624`, `N523`) for Track A1 (overlaps GPU A2).
  - `stage_a2_gen_mpnn`: Track A2 `65-95 aa` open-patch crop + `24`-BB RFD4 + `sushi4_bsa >= 1100` gate
    + multi-chain SolubleMPNN (`<= 6` BBs, `<= 12` `0/0/0` sequences).
  - `stage_a2_af3`: Track A2 Hot-JAX AF3 validation (`Sushi4`, `arm2_n624_a3g3f`, `apo`, + `homodimer`
    & CPU `ReGlyco` on hits `sushi4_ipTM >= 0.65`) + `m2_a2_r5_ctl`.
  - `stage_a_combine`: Combine A1 + A2 into `m2_recovery_combined.tsv` & `m2_recovery_promoted.tsv`
    (capping A1 at `<= 2` rows in promoted table for backbone diversity).
  - `stage_b`: Track B 2-state `af3_hall` (`glyco` + lazy `bare`, `4 x 25` steps across Arms B1/B2
    x `ntf2_04`/`ntf2_05`, Step-25 continuation/circuit breaker to 60 steps, + all 3 mandatory controls
    `WT_LECTIN-Gal3C-C173S`, `WT_LECTIN-Gal3C-C173S-R186S`, `ntf2_04_scrambled_ctl`, + `full994_a3g3f`
    on `Sushi4+A3G3F` passers).
  - `stage_report`: Aggregate timings, stage tables, and `argon_audit.py` verdicts into JSON.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import subprocess
import sys
import time
import zlib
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
import colab_m2_worker as m2_worker  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave8 as w8  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as m1w  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import mcmc as hall_mcmc  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_recovery_dryrun")

# ---------------- Default Server Paths ----------------
DEFAULT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_recovery_dryrun"
DEFAULT_FULL_BARE_CIF = m1w.DEFAULT_FULL_BARE_CIF
DEFAULT_FULL_BARE_JSON = m1w.DEFAULT_FULL_BARE_JSON
DEFAULT_ARM2_CIF = w10.DEFAULT_ARM2_A3G3F_CIF
DEFAULT_ARM2_MSA_JSON = w10.DEFAULT_MSA_JSON
DEFAULT_GAL3C_MSA_JSON = m1w.DEFAULT_GAL3C_MSA_JSON
DEFAULT_M1V3_PILOT_DIR = m1w.DEFAULT_M1V3_PILOT_DIR
DEFAULT_JAX_CACHE = w8.DEFAULT_JAX_CACHE
DEFAULT_RFD4_DIR = "<DATA_ROOT>/pd/tools/rfd4_proteina"
DEFAULT_RFD4_GEN = "<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate"
DEFAULT_RFD4_DATA = "<DATA_ROOT>/pd/weights/rfd4_proteina/data_path"
DEFAULT_MPNN_PY = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
DEFAULT_MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
DEFAULT_SOL_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
DEFAULT_SC_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt"
DEFAULT_REGLYCO_BIN = "<DATA_ROOT>/pd/tools/reglyco/bin/reglyco"
DEFAULT_REGLYCO_GLYCANS = "<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/glycans.tsv"
DEFAULT_REGLYCO_CACHE = "<DATA_ROOT>/pd/runs/2026-11-23_N624_reglyco_full/cache"

RECOVERY_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1280, 1536)

# ---------------- Exact Starting Seeds (Spec Sections 1 & 2) ----------------
A1_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "design_id": "a1_s01_035_sol2",
        "parent_backbone_id": "s01_m2_s345_035",
        "parent_wt_id": "s01_m2_s345_035_sol2",
        "mcmc_seed": 11,
        "sequence": "SFEEILEEAKERLEKLLKDEKSKSEEEVENIVDQVMWEVEQEHTLSEEQREELRRELREHARKLLE",
    },
    {
        "design_id": "a1_s01_035_sol1",
        "parent_backbone_id": "s01_m2_s345_035",
        "parent_wt_id": "s01_m2_s345_035_sol1",
        "mcmc_seed": 12,
        "sequence": "RFEEILREAEERLRRLFEEEKLESEEEAEGLVDQVLWEVEQEHELSEEQREELRERLLEFARELLE",
    },
)

B_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "seed_key": "ntf2_04",
        "source_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03",
        "parent_backbone_id": "m1v2_opt1a_ctx_cath_3_10_450_06",
        "sequence": (
            "TYTEEQIQQALTRVFNDADFVAEATAIGAAVSGHTYTDASWTDVEVKRIGKGKFEVTYTSSGVEDGVAYT"
            "RKQTFLVEVNENGEVTAYKQLGTSYTADQKATREAQNKALLNKYLQKALAAL"
        ),
        "free_holo_rel": (
            "p3/af3_out/m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_pos/"
            "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_pos_model.cif"
        ),
        "fallback_packed_rel": (
            "p2/mpnn_out/m1v2_opt1a_ctx_cath_3_10_450_06/T02/packed/"
            "m1v2_opt1a_ctx_cath_3_10_450_06_packed_5_1.pdb"
        ),
    },
    {
        "seed_key": "ntf2_05",
        "source_id": "m1v3_opt1a_v3_cath_3_10_450_11_lmpnn09",
        "parent_backbone_id": "m1v3_opt1a_v3_cath_3_10_450_11",
        "sequence": (
            "SAATEALAKKVLAEYLKKQKNQDTTGSTQSGTLDAAGDTQDSETTVTVDGKDYTVVTHTERLDDGTLRTV"
            "GEIRDADGRVIARYEVTIDEVLWQRMYNGDDAAYATVLKTYEDALEIVS"
        ),
        "free_holo_rel": (
            "p3/af3_out/m1v3_opt1a_v3_cath_3_10_450_11_lmpnn09_pos/"
            "m1v3_opt1a_v3_cath_3_10_450_11_lmpnn09_pos_model.cif"
        ),
        "fallback_packed_rel": (
            "p2/mpnn_out/m1v3_opt1a_v3_cath_3_10_450_11/T01/packed/"
            "m1v3_opt1a_v3_cath_3_10_450_11_packed_6_1.pdb"
        ),
    },
)

B_TRAJ_SPECS: tuple[dict[str, Any], ...] = (
    {"design_id": "B1_ntf2_04_surf", "arm": "B1", "seed_key": "ntf2_04", "mcmc_seed": 21},
    {"design_id": "B1_ntf2_05_surf", "arm": "B1", "seed_key": "ntf2_05", "mcmc_seed": 22},
    {"design_id": "B2_ntf2_04_full", "arm": "B2", "seed_key": "ntf2_04", "mcmc_seed": 23},
    {"design_id": "B2_ntf2_05_full", "arm": "B2", "seed_key": "ntf2_05", "mcmc_seed": 24},
)


# ---------------- Pure Helper Functions ----------------
def _as_float(val: Any, default: float = 0.0) -> float:
    if val in (None, "", "NA", "N/A"):
        return default
    return float(val)


def _as_int(val: Any, default: int = 0) -> int:
    if val in (None, "", "NA", "N/A"):
        return default
    return int(round(float(val)))


def _patch_a3m_query_pos(a3m_text: str, pos_0based: int, expected_wt: str, mut_aa: str) -> str:
    """Patch ONLY query row 0 at 0-based query column `pos_0based` in an A3M string."""
    if not a3m_text.strip():
        return a3m_text
    recs = hall_pred.parse_a3m(a3m_text)
    if not recs:
        return a3m_text
    q_hdr, q_seq = recs[0]
    chars = list(q_seq)
    col = 0
    patched = False
    for idx, ch in enumerate(chars):
        if ch.islower():
            continue
        if col == int(pos_0based):
            if ch.upper() != expected_wt.upper():
                raise ValueError(
                    f"A3M query col {pos_0based} is {ch!r}, expected {expected_wt!r}"
                )
            chars[idx] = mut_aa.upper()
            patched = True
            break
        col += 1
    if not patched:
        raise ValueError(f"A3M query row shorter than pos_0based={pos_0based} (cols={col})")
    recs[0] = (q_hdr, "".join(chars))
    return "".join(f"{h}\n{s}\n" for h, s in recs)


def patch_gal3c_r186s_msa_payload(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    wt_seq: str = cs.GAL3C_C173S_SEQ,
    mut_pos_0based: int = 73,
    mut_aa: str = "S",
) -> dict[str, Any]:
    """Patch WT Gal-3C AF3 data JSON for `R186S`: query row 0 pos 73 `R->S`, `templates=[]`."""
    if isinstance(gal3c_msa_json, (str, Path)):
        payload = json.loads(Path(gal3c_msa_json).read_text(encoding="utf-8"))
    else:
        payload = copy.deepcopy(dict(gal3c_msa_json))

    wt_clean = wt_seq.strip().upper()
    if len(wt_clean) <= mut_pos_0based or wt_clean[mut_pos_0based] != "R":
        raise ValueError(f"Expected 'R' at 0-based pos {mut_pos_0based} in WT Gal3C sequence")
    mut_seq = wt_clean[:mut_pos_0based] + mut_aa.upper() + wt_clean[mut_pos_0based + 1 :]

    prot: dict[str, Any] | None = None
    if "sequences" in payload:
        for ent in payload["sequences"]:
            if isinstance(ent, dict) and "protein" in ent:
                prot = ent["protein"]
                break
    elif isinstance(payload, dict):
        prot = payload
    if prot is None:
        raise ValueError("No protein entry found in Gal3C MSA JSON payload")

    prot["sequence"] = mut_seq
    prot["unpairedMsa"] = _patch_a3m_query_pos(str(prot.get("unpairedMsa") or ""), mut_pos_0based, "R", mut_aa)
    raw_paired = str(prot.get("pairedMsa") or "")
    prot["pairedMsa"] = _patch_a3m_query_pos(raw_paired, mut_pos_0based, "R", mut_aa) if raw_paired.strip() else ""
    prot["templates"] = []
    return payload


def patch_gal3c_r186s_msa_fields(
    gal3c_msa_json: Path | Mapping[str, Any],
    *,
    wt_seq: str = cs.GAL3C_C173S_SEQ,
    mut_pos_0based: int = 73,
    mut_aa: str = "S",
) -> tuple[str, str, list[Any]]:
    """Return `(unpairedMsa, pairedMsa, [])` for `WT_LECTIN-Gal3C-C173S-R186S` via `extract_msa_fields`."""
    patched_payload = patch_gal3c_r186s_msa_payload(
        gal3c_msa_json, wt_seq=wt_seq, mut_pos_0based=mut_pos_0based, mut_aa=mut_aa
    )
    mut_seq = wt_seq[:mut_pos_0based] + mut_aa.upper() + wt_seq[mut_pos_0based + 1 :]
    unpaired, paired, templates = hall_pred.extract_msa_fields(patched_payload, mut_seq)
    return unpaired, paired, list(templates)


def extract_pocket_mask_exclude(
    free_holo_path: Path,
    *,
    binder_chain: str = "B",
    cutoff: float = 5.0,
) -> list[int]:
    """Extract sorted 1-based binder residue indices within `<= cutoff` A heavy-atom of sugar atoms."""
    atoms = cc.parse_struct_heavy_atoms(Path(free_holo_path))
    b_atoms = [a for a in atoms if str(a["chain"]) == str(binder_chain)]
    s_atoms = [
        a for a in atoms
        if str(a["chain"]) != str(binder_chain)
        and (str(a.get("group", "")).strip().upper() == "HETATM" or str(a["chain"]) != "A")
    ]
    if not b_atoms or not s_atoms:
        raise ValueError(
            f"Missing binder ({len(b_atoms)}) or sugar ({len(s_atoms)}) atoms in {free_holo_path}"
        )
    b_res_sorted = sorted({int(a["resnum"]) for a in b_atoms})
    res_to_1based = {rn: idx for idx, rn in enumerate(b_res_sorted, 1)}
    s_xyz = np.asarray([a["xyz"] for a in s_atoms], dtype=np.float64)
    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    dmin = np.linalg.norm(b_xyz[:, None, :] - s_xyz[None, :, :], axis=-1).min(axis=1)
    pocket_1based = sorted(
        {res_to_1based[int(b_atoms[i]["resnum"])] for i in range(len(b_atoms)) if float(dmin[i]) <= float(cutoff)}
    )
    return pocket_1based


def make_clean_scrambled_control(seq: str, seed_tag: str) -> str:
    """Create deterministic composition-matched `0 Cys / 0 Pro / 0 sequon` scrambled negative control."""
    src = str(seq).strip().upper()
    scr = cs.make_scrambled_m1_control(src, seed_tag)
    hyg = w10.count_seq_hygiene(scr)
    if hyg["hygiene_000_ok"] != 1 or len(scr) != len(src) or scr == src:
        raise ValueError(f"Failed to generate valid 0/0/0 scrambled control for {seed_tag}: {hyg}")
    return scr


def build_a1_af3_hall_config(
    *,
    design_id: str,
    binder_seq: str,
    s4_crop_seq: str,
    full_bare_json: Path,
    full_bare_cif: Path,
    out_dir: Path,
    jax_cache_dir: Path,
    mcmc_seed: int,
    steps: int = 50,
    tmp_root: str = "<DATA_ROOT>/tmp",
) -> dict[str, Any]:
    """Build exact Track A1 `af3_hall` config (`Sushi4 549..632 + N624 A3G3F`, Spec §1)."""
    cfg = hall_cfg.load_config(None)
    cfg.update(
        {
            "name": design_id,
            "job": design_id,
            "out_dir": str(out_dir),
            "log_dir": str(out_dir),
            "tmp_root": str(tmp_root),
            "jax_cache_dir": str(jax_cache_dir),
            "binder_seq": binder_seq.strip().upper(),
            "states": [
                {
                    "name": "glyco",
                    "weight": 1.0,
                    "chains": [
                        {
                            "type": "protein",
                            "id": "A",
                            "mutable": False,
                            "sequence": s4_crop_seq.strip().upper(),
                            "msa_json": str(full_bare_json),
                        },
                        {"type": "protein", "id": "B", "mutable": True},
                        {
                            "type": "glycan",
                            "anchor_chain": "A",
                            "anchor_res_1based": int(m1w.SUSHI4_CROP_N624_RES),
                            "glycoform": "A3G3F",
                        },
                    ],
                }
            ],
            "losses": "protein_iptm,ipsae_min,plddt,ctld_clash,rg,solubility",
            "loss_weights": "2.0,1.0,0.4,0.25,0.3,0.4",
            "ctld_clash_ref_cif": str(full_bare_cif),
            "ctld_s4_ref_range": [549, 611],
            "ctld_pred_s4_range": [1, 63],
            "ctld_hv_cutoff": 3.0,
            "ctld_ca_cutoff": 4.0,
            "solubility_sasa_context": "monomer",
            "solubility_target_pct": 10,
            "solubility_w_hyd": 1.0,
            "solubility_w_chg": 1.0,
            "solubility_w_pi": 1.0,
            "solubility_w_comp": 1.0,
            "solubility_w_lc": 1.0,
            "solubility_w_zd": 1.0,
            "steps": int(steps),
            "proposals_per_step": 1,
            "num_recycles": 3,
            "num_diffusion_samples": 1,
            "buckets": [256, 384, 512],
            "T_init": 0.03,
            "half_life": 25.0,
            "temp_schedule": "exp",
            "mutation_rate": "3-1",
            "mutation_method": "blosum",
            "mask_mode": "all",
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "save_trajectory": "accepted",
            "seed": int(mcmc_seed),
        }
    )
    return cfg


def build_b_af3_hall_config(
    *,
    design_id: str,
    arm: str,
    binder_seq: str,
    s4_crop_seq: str,
    full_bare_json: Path,
    full_bare_cif: Path,
    out_dir: Path,
    jax_cache_dir: Path,
    mcmc_seed: int,
    mask_exclude: Sequence[int] | None = None,
    steps: int = 25,
    tmp_root: str = "<DATA_ROOT>/tmp",
) -> dict[str, Any]:
    """Build exact Track B 2-state (`glyco` + lazy `bare`) `af3_hall` config (Spec §2)."""
    is_b1 = str(arm).upper() == "B1"
    cfg = hall_cfg.load_config(None)
    cfg.update(
        {
            "name": design_id,
            "job": design_id,
            "out_dir": str(out_dir),
            "log_dir": str(out_dir),
            "tmp_root": str(tmp_root),
            "jax_cache_dir": str(jax_cache_dir),
            "binder_seq": binder_seq.strip().upper(),
            "target_seq": s4_crop_seq.strip().upper(),
            "target_n624_1based": int(m1w.SUSHI4_CROP_N624_RES),
            "target_n_pos": int(m1w.SUSHI4_CROP_N624_RES),
            "glycoform": "A3G3F",
            "include_bare": True,
            "target_msa_json": str(full_bare_json),
            "lazy_bare_interval": 3,
            "losses": "glyco_delta,solubility",
            "loss_weights": "1.0,0.45",
            # Glycan engagement
            "w_glycan_iptm": 2.0,
            "w_ipsae_glycan": 1.0,
            "w_glycan_contacts": 0.60,
            "w4_hbonds_glycan": 0.05,
            "w_nonstem_sugars": 0.30,
            "w_ch_pi": 0.15,
            # Protein-drift & bare-decoy suppression
            "w_protein_iptm_pen": 1.5,
            "protein_iptm_floor": 0.15,
            "w_excess_sushi4": 0.04,
            "sushi4_max_contacts": 0,
            "w2_delta_iptm": 0.50,
            "w1_ipsae_glyco": 0.0,
            "w3_delta_ipsae": 0.0,
            # Fold, globularity & whole-enzyme steric hygiene
            "w_binder_plddt": 0.40,
            "w_stereo_penalty": 1.0,
            "w_rg_penalty": 0.30,
            "w5_rmsd_core": 0.0,
            "ctld_clash_ref_cif": str(full_bare_cif),
            "ctld_s4_ref_range": [549, 611],
            "ctld_pred_s4_range": [1, 63],
            "ctld_hv_cutoff": 3.0,
            "ctld_ca_cutoff": 4.0,
            "ctld_clash_weight": 0.05,
            # Solubility v2
            "solubility_sasa_context": "monomer",
            "solubility_target_pct": 10,
            "solubility_w_hyd": 1.0,
            "solubility_w_chg": 1.0,
            "solubility_w_pi": 1.0,
            "solubility_w_comp": 1.0,
            "solubility_w_lc": 1.0,
            "solubility_w_zd": 1.0,
            # MCMC schedule
            "steps": int(steps),
            "proposals_per_step": 1,
            "num_recycles": 3,
            "num_diffusion_samples": 1,
            "buckets": [256, 384, 512],
            "T_init": 0.04,
            "half_life": 15.0,
            "temp_schedule": "exp",
            "mutation_rate": "4-1",
            "mutation_method": "blosum" if is_b1 else "carb_blosum",
            "mask_mode": "surface" if is_b1 else "all",
            "mask_exclude": list(mask_exclude) if (is_b1 and mask_exclude) else None,
            "wf_cap_frac": 0.12,
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "save_trajectory": "accepted",
            "seed": int(mcmc_seed),
        }
    )
    return cfg


def evaluate_m2_recovery_pass(row: Mapping[str, Any], *, require_reglyco: bool = True) -> int:
    """Evaluate all Track A Spec §1 downstream hard gates on one M2 candidate row."""
    if _as_int(row.get("is_ctl")) == 1:
        return 0
    reg_ok = True
    if require_reglyco:
        reg_ok = (
            _as_float(row.get("reglyco_n624_accept"), 0.0) >= 0.80
            and _as_float(row.get("reglyco_n523_accept"), 0.0) >= 0.90
        )
    return int(
        _as_float(row.get("sushi4_ipTM")) >= 0.70
        and _as_float(row.get("arm2_binder_vs_target_iptm")) >= 0.70
        and _as_float(row.get("sushi4_ipSAE")) >= 0.35
        and _as_float(row.get("binder_pLDDT")) >= 80.0
        and _as_float(row.get("apo_pLDDT")) >= 75.0
        and _as_int(row.get("apo_monomer_ok")) == 1
        and _as_float(row.get("homodimer_ipTM"), 1.0) < 0.25
        and _as_int(row.get("m2_sushi4_c45")) >= 15
        and _as_int(row.get("fusion_ctld_c45"), 999) == 0
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_int(row.get("globularity_ok")) == 1
        and _as_float(row.get("rg_norm"), 99.0) <= 2.70
        and _as_float(row.get("max_single_helix_frac"), 1.0) <= 0.55
        and _as_float(row.get("d_term_glycent"), 99.0) <= 28.0
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("pro_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
        and reg_ok
    )


def evaluate_m1_recovery_pass(row: Mapping[str, Any]) -> int:
    """Evaluate all Track B Spec §2 hard gates on one de novo M1 candidate row."""
    if _as_int(row.get("is_ctl")) == 1 or str(row.get("design_id", "")).upper().startswith("WT_LECTIN"):
        return 0
    g_ip = _as_float(row.get("glyco_ipTM"))
    b_ip = _as_float(row.get("bare_sushi4_ipTM"), 1.0)
    return int(
        _as_int(row.get("binds_glyco_ok")) == 1
        and g_ip >= 0.40
        and _as_int(row.get("m1_n624_gly_c45")) >= 15
        and _as_int(row.get("m1_n624_hbonds")) >= 6
        and _as_int(row.get("m1_sushi4_c45"), 999) <= 5
        and _as_float(row.get("protein_ipTM"), 1.0) <= 0.20
        and b_ip < 0.25
        and (g_ip - b_ip) >= 0.25
        and _as_int(row.get("full_bare_clash_3A"), 999) == 0
        and _as_float(row.get("binder_pLDDT")) >= 75.0
        and _as_float(row.get("apo_pLDDT")) >= 75.0
        and _as_int(row.get("apo_monomer_ok")) == 1
        and _as_float(row.get("rg_norm"), 99.0) <= 2.70
        and _as_int(row.get("cys_cnt"), 1) == 0
        and _as_int(row.get("pro_cnt"), 1) == 0
        and _as_int(row.get("sequon_cnt"), 1) == 0
    )


def build_promoted_m2_table(
    a1_rows: Sequence[Mapping[str, Any]],
    a2_rows: Sequence[Mapping[str, Any]],
    *,
    max_a1_promoted: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Combine A1 + A2 into `(combined_rows, promoted_rows)` capping A1 at `<= max_a1_promoted`."""
    combined = [dict(r) for r in a1_rows] + [dict(r) for r in a2_rows]

    def _rank_key(r: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            -_as_int(r.get("m2_recovery_pass")),
            -_as_float(r.get("arm2_binder_vs_target_iptm")),
            -_as_float(r.get("sushi4_ipTM")),
            _as_int(r.get("full_bare_clash_3A"), 999),
            str(r.get("design_id") or ""),
        )

    a1_cands = sorted([dict(r) for r in a1_rows if _as_int(r.get("is_ctl")) != 1], key=_rank_key)
    a2_cands = sorted([dict(r) for r in a2_rows if _as_int(r.get("is_ctl")) != 1], key=_rank_key)
    ctls = [dict(r) for r in combined if _as_int(r.get("is_ctl")) == 1]

    a1_pass = [r for r in a1_cands if _as_int(r.get("m2_recovery_pass")) == 1][: int(max_a1_promoted)]
    a2_pass = [r for r in a2_cands if _as_int(r.get("m2_recovery_pass")) == 1]

    promoted: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for r in a1_pass + a2_pass:
        seq = str(r.get("sequence") or "").strip().upper()
        if seq and seq in seen_seqs:
            continue
        if seq:
            seen_seqs.add(seq)
        promoted.append(r)
    promoted.extend(ctls)
    return combined, promoted


def _best_clean_from_hall_dir(traj_dir: Path, fallback_seq: str) -> tuple[str, dict[str, Any]]:
    """Extract best `0/0/0` sequence and summary metrics from an `af3_hall` output directory."""
    bs_path = traj_dir / "best_summary.json"
    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        for skey, mkey in (("best_clean_sequence", "best_clean_metrics"), ("best_sequence", "best_metrics")):
            seq = str(bs.get(skey) or "").strip().upper()
            if seq and w10.count_seq_hygiene(seq)["hygiene_000_ok"] == 1:
                return seq, dict(bs.get(mkey) or {})
    steps_p = traj_dir / "steps.jsonl"
    if steps_p.exists():
        best_j = -1e9
        best_seq = ""
        best_rec: dict[str, Any] = {}
        for ln in steps_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            seq = str(rec.get("proposed_sequence") or rec.get("sequence") or "").strip().upper()
            if not seq or w10.count_seq_hygiene(seq)["hygiene_000_ok"] != 1:
                continue
            jv = float(rec.get("J", -1e9))
            if jv > best_j:
                best_j = jv
                best_seq = seq
                best_rec = rec
        if best_seq:
            return best_seq, best_rec
    return fallback_seq.strip().upper(), {}


def _write_arm2_complex_pdb_from_cif(cif_path: Path, out_pdb: Path) -> Path:
    """Export Chain A (`arm2` protein) + Chain B (`binder`) from an AF3 CIF to PDB for ReGlyco."""
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    lines: list[str] = []
    serial = 1
    for ch in ("A", "B"):
        ch_atoms = [a for a in atoms if str(a["chain"]) == ch and str(a.get("group", "ATOM")).upper() == "ATOM"]
        if not ch_atoms:
            continue
        last_comp, last_res = "UNK", 1
        for a in ch_atoms:
            last_comp = str(a["comp"]).strip()[:3]
            last_res = int(a["resnum"])
            lines.append(
                cc.format_pdb_line(
                    serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id=ch,
                    res_seq=last_res, xyz=a["xyz"], element=a["el"], record="ATOM",
                )
            )
            serial += 1
        lines.append(f"TER   {serial:5d}      {last_comp:>3s} {ch}{last_res:4d}")
        serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_pdb


def _compute_apo_ca_rmsd(apo_cif: Path, bound_cif: Path, binder_chain: str = "B") -> float:
    """Compute Kabsch CA RMSD (A) between apo binder monomer and bound binder Chain B."""
    apo_atoms = cc.parse_struct_heavy_atoms(apo_cif)
    bnd_atoms = cc.parse_struct_heavy_atoms(bound_cif)
    apo_ca = {int(a["resnum"]): a["xyz"] for a in apo_atoms if str(a["atom"]).strip() == "CA"}
    bnd_ca = {
        int(a["resnum"]): a["xyz"]
        for a in bnd_atoms
        if str(a["chain"]) == binder_chain and str(a["atom"]).strip() == "CA"
    }
    common = sorted(set(apo_ca) & set(bnd_ca))
    if len(common) < 3:
        return 99.9
    _, _, rmsd = cc.kabsch_align(
        np.asarray([apo_ca[r] for r in common], dtype=np.float64),
        np.asarray([bnd_ca[r] for r in common], dtype=np.float64),
    )
    return round(float(rmsd), 4)


def _run_or_load_af3(
    runner: Any,
    sub_dir: Path,
    jname: str,
    payload: dict[str, Any],
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    od = sub_dir / jname
    if (od / f"{jname}_summary_confidences.json").exists():
        LOG.info("Resuming cached AF3 job: %s", jname)
        return hall_pred._read_af3_outputs(od, jname)
    return runner.predict_json(payload, od, jname)


def _load_factor_c_msas(full_bare_json: Path) -> tuple[str, str, tuple[str, str, list[Any]], tuple[str, str, list[Any]]]:
    """Load 994-aa Factor C + 84-aa Sushi4(549..632) sequences and MSAs from `full_bare_data.json`."""
    fb_payload = json.loads(Path(full_bare_json).read_text(encoding="utf-8"))
    fb_seq = str(fb_payload["sequences"][0]["protein"]["sequence"]).strip().upper()
    if len(fb_seq) != m1w.FULL_BARE_LEN or fb_seq[m1w.FULL_BARE_N624_RES - 1 : m1w.FULL_BARE_N624_RES + 2] != "NGT":
        raise ValueError(f"Unexpected full_bare_data.json seq (len={len(fb_seq)})")
    s4_crop_seq = fb_seq[m1w.SUSHI4_CROP_START - 1 : m1w.SUSHI4_CROP_END]
    if len(s4_crop_seq) != 84 or s4_crop_seq[m1w.SUSHI4_CROP_N624_RES - 1 : m1w.SUSHI4_CROP_N624_RES + 2] != "NGT":
        raise ValueError(f"Unexpected Sushi4 crop 549..632 (len={len(s4_crop_seq)})")
    fb_msa = hall_pred.extract_msa_fields(fb_payload, fb_seq)
    s4_msa = hall_pred.extract_msa_fields(fb_payload, s4_crop_seq)
    return fb_seq, s4_crop_seq, fb_msa, s4_msa


def _evaluate_m2_candidate_af3(
    *,
    design_id: str,
    parent_backbone_id: str,
    parent_wt_id: str,
    sequence_track: str,
    seq: str,
    is_ctl: int,
    af3_root: Path,
    reglyco_pdb_dir: Path,
    arm2_seq: str,
    sushi4_63_seq: str,
    msa_s4: tuple[str, str, list[Any]] | None,
    msa_arm2_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None,
    full_bare_atoms: Sequence[Mapping[str, Any]],
    arm2_atoms: Sequence[Mapping[str, Any]],
    runner: Any,
    run_homodimer_if_hit_only: bool = False,
    hit_threshold: float = 0.65,
    extra_fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run orthogonal AF3 (`Sushi4`, `arm2_n624_a3g3f`, `apo`, optional `homodimer`) + geometry for one M2 design."""
    hyg = w10.count_seq_hygiene(seq)
    jn_s4 = f"{design_id}_sushi4_s1".lower()
    pl_s4 = hall_pred.build_af3_glyco_json(
        name=jn_s4, target_seq=sushi4_63_seq, target_n624_1based=624 - 573,
        glycoform=None, binder_seq=seq, target_msa_fields=msa_s4, seed=1,
    )
    cp_s4, sm_s4, cf_s4 = _run_or_load_af3(runner, af3_root / "sushi4", jn_s4, pl_s4)
    m_s4 = w10.compute_m2_af3_metrics(cif_path=cp_s4, summary=sm_s4, confidences=cf_s4, ref_design_path=None)

    jn_a2 = f"{design_id}_arm2_a3g3f_s1".lower()
    pl_a2 = cs.build_arm2_n624_a3g3f_af3_json(
        name=jn_a2, arm2_seq=arm2_seq, binder_seq=seq, msa_cache=msa_arm2_cache, seed=1,
    )
    cp_a2, sm_a2, cf_a2 = _run_or_load_af3(runner, af3_root / "arm2", jn_a2, pl_a2)
    m_a2 = w10.compute_m2_af3_metrics(cif_path=cp_a2, summary=sm_a2, confidences=cf_a2, ref_design_path=None)
    ip_bk = gb.extract_af3_chain_iptms(sm_a2, bare=False)
    sc_a2 = cs.score_ternary_dual_structure(
        cp_a2, m2_range=(1, len(seq)), m1_range=(0, -1), full_bare_atoms=full_bare_atoms,
    )

    jn_apo = f"{design_id}_apo_s1".lower()
    pl_apo = {
        "name": jn_apo,
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {"protein": {"id": "B", "sequence": seq, "unpairedMsa": f">B\n{seq}\n", "pairedMsa": "", "templates": []}}
        ],
    }
    cp_apo, _, cf_apo = _run_or_load_af3(runner, af3_root / "apo", jn_apo, pl_apo)
    apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)
    apo_rmsd = _compute_apo_ca_rmsd(cp_apo, cp_a2, binder_chain="B")
    apo_ok = int(apo_plddt >= 75.0 and apo_rmsd <= 2.0)

    do_hd = (not run_homodimer_if_hit_only) or (float(m_s4["ipTM"]) >= float(hit_threshold)) or (is_ctl == 1)
    if do_hd:
        jn_hd = f"{design_id}_homodimer_s1".lower()
        pl_hd = w10.build_homodimer_af3_json(name=jn_hd, binder_seq=seq, seed=1)
        _, sm_hd, _ = _run_or_load_af3(runner, af3_root / "homodimer", jn_hd, pl_hd)
        hd_iptm: Any = round(float(sm_hd.get("iptm") or 0.0), 4)
    else:
        hd_iptm = ""

    a2_atoms = cc.parse_struct_heavy_atoms(cp_a2)
    glob = cc.compute_globularity_metrics(a2_atoms, chain_id="B")
    a2_prot = [a for a in a2_atoms if str(a["chain"]) in ("A", "B")]
    ev_fb = cc.evaluate_m2_full_bare_and_terminus(
        a2_prot, full_bare_atoms, arm2_atoms, hv_cutoff=3.0, max_d_term_glycent=28.0, min_term_rasa=0.40,
    )
    arm2_pdb = _write_arm2_complex_pdb_from_cif(cp_a2, reglyco_pdb_dir / f"{design_id}_arm2.pdb")

    row: dict[str, Any] = {
        **w10.make_lineage_fields(
            module_role="M2_RECOVERY",
            parent_backbone_id=parent_backbone_id,
            sequence_track=sequence_track,
            parent_wt_id=parent_wt_id,
            oracle_seed="1",
            seq=seq,
        ),
        "design_id": design_id,
        "is_ctl": int(is_ctl),
        **hyg,
        **(dict(extra_fields) if extra_fields else {}),
        "sushi4_ipTM": m_s4["ipTM"],
        "sushi4_ipSAE": m_s4["ipSAE"],
        "binder_pLDDT": m_s4["binder_pLDDT"],
        "arm2_ipTM": m_a2["ipTM"],
        "arm2_binder_vs_target_iptm": round(float(ip_bk["glyco_binder_vs_target_iptm"]), 4),
        "arm2_ipSAE": m_a2["ipSAE"],
        "arm2_binder_pLDDT": m_a2["binder_pLDDT"],
        "m2_sushi4_c45": sc_a2["m2_sushi4_c45"],
        "fusion_ctld_c45": sc_a2["fusion_ctld_c45"],
        "full_bare_clash_3A": sc_a2["full_bare_clash_3A"],
        "full_bare_0clash_ok": sc_a2["full_bare_0clash_ok"],
        "apo_pLDDT": apo_plddt,
        "apo_ca_rmsd": apo_rmsd,
        "apo_monomer_ok": apo_ok,
        "homodimer_ipTM": hd_iptm,
        **glob,
        "sushi4_bsa": ev_fb["sushi4_bsa"],
        "min_dist_n624_nd2": ev_fb["min_dist_n624_nd2"],
        "best_fusion_term": ev_fb["best_fusion_term"],
        "d_term_glycent": ev_fb["d_term_glycent"],
        "geodesic_n523": ev_fb["geodesic_n523"],
        "directed_term_ok": ev_fb["directed_term_ok"],
        "reglyco_n624_accept": "",
        "reglyco_n523_accept": "",
        "reglyco_both_ok": "",
        "m2_recovery_pass": 0,
        "sushi4_cif": str(cp_s4),
        "arm2_cif": str(cp_a2),
        "apo_cif": str(cp_apo),
        "arm2_complex_pdb": str(arm2_pdb),
    }
    return row


def _run_reglyco_on_m2_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    rg_dir: Path,
    reglyco_bin: str,
    reglyco_glycans: str,
    reglyco_cache: str,
    jobs: int = 8,
    min_s4_iptm_filter: float | None = None,
) -> list[dict[str, Any]]:
    """Run offline CPU `ReGlyco` (`A:624` and `A:523`) on M2 rows with valid `arm2_complex_pdb`."""
    rg_dir.mkdir(parents=True, exist_ok=True)
    a3g3f_id = "G89637WE"
    if Path(reglyco_glycans).exists():
        for ln in Path(reglyco_glycans).read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#"):
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[0].strip() == "main":
                    a3g3f_id = parts[1].strip()
                    break
    rg_glycans = rg_dir / "a3g3f_only.tsv"
    rg_glycans.write_text(f"A3G3F\t{a3g3f_id}\n", encoding="utf-8")

    targets: list[Mapping[str, Any]] = []
    for r in rows:
        pdb_p = Path(str(r.get("arm2_complex_pdb") or ""))
        if not pdb_p.exists():
            continue
        if _as_int(r.get("is_ctl")) == 1:
            continue
        if min_s4_iptm_filter is not None and _as_float(r.get("sushi4_ipTM")) < float(min_s4_iptm_filter):
            continue
        targets.append(r)

    def _run_site(site_str: str, out_tsv: Path, work_sub: Path) -> dict[str, dict[str, str]]:
        if targets and not out_tsv.exists():
            cmd = [sys.executable, str(DESIGN_DIR / "reglyco_score.py"), "--reglyco", str(reglyco_bin)]
            for rec in targets:
                cmd.extend(["--complex", f"{rec['design_id']}={rec['arm2_complex_pdb']}"])
            cmd.extend(
                [
                    "--glycans", str(rg_glycans), "--auto-uniprot-624", "--site", site_str,
                    "--frames", "100", "--seeds", "1", "--cache", str(reglyco_cache),
                    "--workdir", str(work_sub), "--out", str(out_tsv), "--jobs", str(int(jobs)),
                ]
            )
            subprocess.run(cmd, check=True)
        return {str(rr["complex"]): rr for rr in gb.read_tsv(out_tsv)} if out_tsv.exists() else {}

    m624 = _run_site("A:624", rg_dir / "scores_n624.tsv", rg_dir / "work_n624")
    m523 = _run_site("A:523", rg_dir / "scores_n523.tsv", rg_dir / "work_n523")

    out: list[dict[str, Any]] = []
    for r in rows:
        rc = dict(r)
        did = str(rc["design_id"])
        if did in m624 or did in m523:
            r6, r5 = m624.get(did, {}), m523.get(did, {})
            acc6_w, acc6_wo = _as_float(r6.get("acc_with")), _as_float(r6.get("acc_without"))
            acc5_w, acc5_wo = _as_float(r5.get("acc_with")), _as_float(r5.get("acc_without"))
            ratio6 = round((acc6_w / acc6_wo) if acc6_wo > 0 else 0.0, 4)
            ratio5 = round((acc5_w / acc5_wo) if acc5_wo > 0 else 0.0, 4)
            rc["reglyco_n624_accept"] = ratio6
            rc["reglyco_n523_accept"] = ratio5
            rc["reglyco_both_ok"] = int(ratio6 >= 0.80 and ratio5 >= 0.90)
        rc["m2_recovery_pass"] = evaluate_m2_recovery_pass(rc, require_reglyco=True)
        out.append(rc)
    return out


# ---------------- Stage Implementations ----------------
def cmd_dry_check(args: argparse.Namespace) -> int:
    """CPU-only verification of all seeds, controls, hygiene (`0/0/0`), and `af3_hall` configs."""
    print("=== Wave 10 Recovery Dry-Run Check (Order 1: A1 -> A2 -> B) ===")
    for s in A1_SEEDS:
        hyg = w10.count_seq_hygiene(s["sequence"])
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"A1 seed {s['design_id']} failed 0/0/0: {hyg}")
        print(f"  [A1] {s['design_id']} len={hyg['binder_len']} seed={s['mcmc_seed']} hyg000=1")
    a1_ctl = make_clean_scrambled_control(A1_SEEDS[0]["sequence"], "s01_035_r5_ctl")
    print(f"  [A1 -ctl] s01_035_r5_ctl len={len(a1_ctl)} hyg000=1")

    max_a2_tokens = 220 + 49 + 95
    if max_a2_tokens > 384:
        raise ValueError(f"A2 token budget {max_a2_tokens} > 384")
    print(f"  [A2] 65-95 aa open-patch crop max_tokens={max_a2_tokens} <= 384, min_sushi4_bsa=1100.0 A^2")

    for s in B_SEEDS:
        hyg = w10.count_seq_hygiene(s["sequence"])
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"B seed {s['seed_key']} failed 0/0/0: {hyg}")
        print(f"  [B] {s['seed_key']} ({s['source_id']}) len={hyg['binder_len']} bb={s['parent_backbone_id']} hyg000=1")
    b_ctl = make_clean_scrambled_control(B_SEEDS[0]["sequence"], "ntf2_04_scrambled_ctl")
    assert cs.GAL3C_C173S_SEQ.count("C") == 0
    assert cs.GAL3C_C173S_R186S_SEQ.count("C") == 0 and cs.GAL3C_C173S_R186S_SEQ[73] == "S"
    print(
        f"  [B controls] WT_LECTIN-Gal3C-C173S (0 Cys), WT_LECTIN-Gal3C-C173S-R186S (0 Cys, pos73=S), "
        f"ntf2_04_scrambled_ctl (len={len(b_ctl)}, hyg000=1)"
    )

    dummy_s4 = "A" * 50 + "NGT" + "A" * 31
    c_a1 = build_a1_af3_hall_config(
        design_id="a1_check", binder_seq=A1_SEEDS[0]["sequence"], s4_crop_seq=dummy_s4,
        full_bare_json=Path(args.full_bare_json), full_bare_cif=Path(args.full_bare_cif),
        out_dir=Path(args.run) / "a1" / "check", jax_cache_dir=Path(args.jax_cache_dir), mcmc_seed=11,
    )
    c_b1 = build_b_af3_hall_config(
        design_id="b1_check", arm="B1", binder_seq=B_SEEDS[0]["sequence"], s4_crop_seq=dummy_s4,
        full_bare_json=Path(args.full_bare_json), full_bare_cif=Path(args.full_bare_cif),
        out_dir=Path(args.run) / "b" / "check", jax_cache_dir=Path(args.jax_cache_dir),
        mcmc_seed=21, mask_exclude=[1, 2, 3],
    )
    print(f"  [A1 config] losses={c_a1['losses']} weights={c_a1['loss_weights']} steps={c_a1['steps']}")
    print(
        f"  [B1 config] losses={c_b1['losses']} weights={c_b1['loss_weights']} "
        f"w_glycan_iptm={c_b1['w_glycan_iptm']} w_protein_iptm_pen={c_b1['w_protein_iptm_pen']} "
        f"lazy_bare_interval={c_b1['lazy_bare_interval']} steps={c_b1['steps']}"
    )
    print("DRY CHECK PASSED")
    return 0


def cmd_stage_a1(args: argparse.Namespace) -> int:
    """Track A1 (GPU): `2 x 50` steps Hot-JAX `af3_hall` + orthogonal AF3 validation + `s01_035_r5_ctl`."""
    run = Path(args.run)
    a1_dir = run / "a1"
    a1_dir.mkdir(parents=True, exist_ok=True)
    _, s4_crop_seq, _, _ = _load_factor_c_msas(Path(args.full_bare_json))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = cs._extract_chain_seq_from_atoms(arm2_atoms, "A")
    sushi4_63_seq = arm2_seq[w10.ARM2_S4_RANGE[0] - 1 : w10.ARM2_S4_RANGE[1]]

    msa_p = Path(args.arm2_msa_json) if args.arm2_msa_json and Path(args.arm2_msa_json).exists() else None
    msa_s4 = hall_pred.extract_msa_fields(msa_p, sushi4_63_seq) if msa_p else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_p, arm2_seq) if msa_p else None
    msa_arm2_cache = {("", arm2_seq): msa_arm2} if msa_arm2 is not None else None

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=(256, 384, 512),
    )

    cands_to_val: list[dict[str, Any]] = []
    for seed_spec in A1_SEEDS:
        did = str(seed_spec["design_id"])
        traj_dir = a1_dir / "hall" / did
        cfg = build_a1_af3_hall_config(
            design_id=did,
            binder_seq=str(seed_spec["sequence"]),
            s4_crop_seq=s4_crop_seq,
            full_bare_json=Path(args.full_bare_json),
            full_bare_cif=Path(args.full_bare_cif),
            out_dir=traj_dir,
            jax_cache_dir=Path(args.jax_cache_dir),
            mcmc_seed=int(seed_spec["mcmc_seed"]),
            steps=int(args.a1_steps),
        )
        if not (traj_dir / ".done_af3_hall").exists():
            LOG.info("Running Track A1 af3_hall: %s (%d steps, seed=%d)", did, int(args.a1_steps), int(seed_spec["mcmc_seed"]))
            hall_mcmc.run(cfg, runner=runner)
        else:
            LOG.info("Resuming completed Track A1 af3_hall: %s", did)
        best_seq, best_met = _best_clean_from_hall_dir(traj_dir, str(seed_spec["sequence"]))
        cands_to_val.append(
            {
                "design_id": did,
                "parent_backbone_id": str(seed_spec["parent_backbone_id"]),
                "parent_wt_id": str(seed_spec["parent_wt_id"]),
                "sequence_track": "af3_hall_a1",
                "sequence": best_seq,
                "is_ctl": 0,
                "extra": {
                    "hall_protein_iptm": round(float(best_met.get("protein_iptm", 0.0)), 4),
                    "hall_dir": str(traj_dir),
                },
            }
        )

    # Mandatory negative control s01_035_r5_ctl (is_ctl=1, 0/0/0)
    ctl_seq = make_clean_scrambled_control(str(A1_SEEDS[0]["sequence"]), "s01_035_r5_ctl")
    cands_to_val.append(
        {
            "design_id": "s01_035_r5_ctl",
            "parent_backbone_id": "s01_m2_s345_035",
            "parent_wt_id": "s01_m2_s345_035_sol2",
            "sequence_track": "scrambled_ctl",
            "sequence": ctl_seq,
            "is_ctl": 1,
            "extra": {"hall_protein_iptm": "", "hall_dir": ""},
        }
    )

    out_rows: list[dict[str, Any]] = []
    for c in cands_to_val:
        row = _evaluate_m2_candidate_af3(
            design_id=c["design_id"],
            parent_backbone_id=c["parent_backbone_id"],
            parent_wt_id=c["parent_wt_id"],
            sequence_track=c["sequence_track"],
            seq=c["sequence"],
            is_ctl=c["is_ctl"],
            af3_root=a1_dir / "af3_val",
            reglyco_pdb_dir=a1_dir / "reglyco_pdbs",
            arm2_seq=arm2_seq,
            sushi4_63_seq=sushi4_63_seq,
            msa_s4=msa_s4,
            msa_arm2_cache=msa_arm2_cache,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
            run_homodimer_if_hit_only=False,
            extra_fields=c["extra"],
        )
        out_rows.append(row)

    w10.write_lineage_tsv(a1_dir / "m2_a1_pre_reglyco.tsv", out_rows)
    w10.write_lineage_tsv(a1_dir / "m2_a1_summary.tsv", out_rows)
    LOG.info("stage_a1 DONE: %d rows -> %s", len(out_rows), a1_dir / "m2_a1_pre_reglyco.tsv")
    return 0


def cmd_stage_a1_reglyco_cpu(args: argparse.Namespace) -> int:
    """Decoupled CPU ReGlyco (`N624`, `N523`) on Track A1 candidates (overlaps GPU Track A2)."""
    run = Path(args.run)
    a1_dir = run / "a1"
    in_tsv = a1_dir / "m2_a1_pre_reglyco.tsv"
    if not in_tsv.exists():
        raise FileNotFoundError(f"Missing {in_tsv}; run stage_a1 first")
    rows = gb.read_tsv(in_tsv)
    enriched = _run_reglyco_on_m2_rows(
        rows,
        rg_dir=a1_dir / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
    )
    w10.write_lineage_tsv(a1_dir / "m2_a1_summary.tsv", enriched)
    LOG.info("stage_a1_reglyco_cpu DONE: %d rows -> %s", len(enriched), a1_dir / "m2_a1_summary.tsv")
    return 0


def cmd_stage_a2_gen_mpnn(args: argparse.Namespace) -> int:
    """Track A2 (GPU RFD4 + SolubleMPNN): `65-95 aa` crop, `24` BBs, `sushi4_bsa >= 1100` gate, multi-chain MPNN."""
    run = Path(args.run)
    a2_dir = run / "a2"
    prep_dir = a2_dir / "prep"
    gen_dir = a2_dir / "gen_rfd4"
    mpnn_in_dir = a2_dir / "mpnn_in"
    mpnn_out_dir = a2_dir / "solmpnn_out"
    for d in (prep_dir, gen_dir, mpnn_in_dir, mpnn_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Build 65-95 aa open-patch Sushi3-4-5 + N624 4-sugar core crop
    crop_stem = "m2_sushi345_glycore_open_crop_65_95"
    crop_map = prep_m2.build_m2_sushi345_crop(
        Path(args.full_bare_cif),
        prep_dir,
        arm2_a3g3f_cif=Path(args.arm2_a3g3f_cif),
        radius_a=14.0,
        min_seg_len=5,
        max_residues=220,
        seg_min=int(args.open_seg_min),
        seg_max=int(args.open_seg_max),
        hotspot_res=prep_m2.OPEN_HOTSPOT_RESIDUES_FULL_BARE,
        include_glycan_core=True,
        stem=crop_stem,
    )
    if int(crop_map["max_total_tokens_with_binder"]) > 384:
        raise ValueError(f"Crop tokens {crop_map['max_total_tokens_with_binder']} > 384")
    spec_yaml = Path(crop_map["spec_yaml"])

    # 2. Run RFD4-Proteina v0.0.3 (24 BBs, batch_size=2, seed=3001; check both gen_rfd4 & gen_rfd4_bs1 on resume)
    gen_bs1_dir = a2_dir / "gen_rfd4_bs1"
    existing_cifs: list[Path] = []
    for cand_gen in (gen_dir, gen_bs1_dir):
        cand_samples = cand_gen / "inference_samples"
        cand_cifs = sorted(cand_samples.rglob("*_generated.cif")) if cand_samples.exists() else []
        if len(cand_cifs) >= int(args.a2_num_replicates):
            gen_dir = cand_gen
            existing_cifs = cand_cifs
            break
        if len(cand_cifs) > len(existing_cifs):
            gen_dir = cand_gen
            existing_cifs = cand_cifs
    if len(existing_cifs) < int(args.a2_num_replicates):
        for bs in (int(args.a2_batch_size), 1):
            out_sub = gen_dir if bs == int(args.a2_batch_size) else (a2_dir / "gen_rfd4_bs1")
            out_sub.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(args.rfd4_gen),
                f"inputs={spec_yaml}",
                f"num_replicates={int(args.a2_num_replicates)}",
                f"batch_size={min(bs, int(args.a2_num_replicates))}",
                f"seed={int(args.a2_seed)}",
                "run_name_=w10_rec_a2_65_95",
                f"out_dir={out_sub}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ]
            LOG.info("Running Track A2 RFD4: %s", " ".join(cmd))
            env = os.environ.copy()
            env.update({"DATA_PATH": str(args.rfd4_data), "WANDB_MODE": "disabled"})
            proc = subprocess.run(cmd, cwd=str(args.rfd4_dir), env=env, text=True, capture_output=True)
            (a2_dir / f"rfd4_bs{bs}.log").write_text(
                (proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""), encoding="utf-8"
            )
            if proc.returncode == 0:
                gen_dir = out_sub
                break
            if bs == 1 or ("out of memory" not in (proc.stderr or "").lower() and "cuda" not in (proc.stderr or "").lower()):
                raise RuntimeError(f"RFD4 A2 failed (rc={proc.returncode}): {(proc.stderr or '')[-1500:]}")
            LOG.warning("RFD4 A2 OOM at batch_size=%d; retrying batch_size=1", bs)

    cifs = sorted((gen_dir / "inference_samples").rglob("*_generated.cif"))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    min_bsa = float(args.min_sushi4_bsa)

    gate_rows: list[dict[str, Any]] = []
    for idx, cif_p in enumerate(cifs, 1):
        bb_id = f"a2_m2_65_95_{idx:03d}"
        clean_pdb = mpnn_in_dir / f"{bb_id}.pdb"
        self_seq, b_len = m2_worker._write_clean_m2_pdb(cc, cif_p, clean_pdb)
        holo_atoms = cc.parse_struct_heavy_atoms(cif_p)
        glob = cc.compute_globularity_metrics(holo_atoms, chain_id="B")
        ev = cc.evaluate_m2_full_bare_and_terminus(
            holo_atoms, full_bare_atoms, arm2_atoms, hv_cutoff=3.0, max_d_term_glycent=28.0, min_term_rasa=0.40,
        )
        flags = m2_worker.evaluate_m2_gate_flags(ev, glob, min_sushi4_bsa=min_bsa)
        gate_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_A2_GEN", parent_backbone_id=bb_id, sequence_track="rfd4_raw",
                    oracle_seed=int(args.a2_seed), seq=self_seq,
                ),
                "design_id": bb_id,
                "binder_len": b_len,
                "raw_cif": str(cif_p),
                "complex_pdb": str(clean_pdb),
                **glob,
                **ev,
                **flags,
            }
        )

    gate_rows.sort(
        key=lambda x: (
            -int(x["m2_gates_pass"]),
            -int(x["m2_shortlist_keep"]),
            -int(x["sushi4_bsa_ok"]),
            -int(x["globularity_ok"]),
            -float(x["sushi4_bsa"]),
            int(x["full_bare_clash_3A"]),
            float(x["d_term_glycent"]),
        )
    )
    w10.write_lineage_tsv(a2_dir / "m2_a2_gates.tsv", gate_rows)

    shortlist = [x for x in gate_rows if int(x["m2_shortlist_keep"]) == 1][: int(args.a2_max_bbs)]
    if not shortlist:
        shortlist = [x for x in gate_rows if int(x["globularity_ok"]) == 1][: int(args.a2_max_bbs)] or gate_rows[: min(3, len(gate_rows))]
    w10.write_lineage_tsv(a2_dir / "m2_a2_shortlist.tsv", shortlist)

    # 3. Multi-chain SolubleMPNN on top <= 6 distinct BBs (8 samples -> top 2 unique 0/0/0, ala<=0.25)
    sol_rows: list[dict[str, Any]] = []
    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        pdb_p = Path(r["complex_pdb"])
        s_seed = zlib.crc32(f"a2_{bb_id}".encode()) % 100000
        cands = m2_worker._run_soluble_mpnn(
            mpnn_py=Path(args.mpnn_py), mpnn_dir=Path(args.mpnn_dir), pdb_path=pdb_p,
            out_dir=mpnn_out_dir / bb_id, binder_len=b_len, seed=s_seed,
            bias_aa="C:-100,P:-100,A:-0.5", n_samples=8,
            sol_ckpt=Path(args.sol_mpnn_ckpt), sc_ckpt=Path(args.sc_mpnn_ckpt),
        )
        kept = 0
        seen: set[str] = set()
        for c in cands:
            seq = str(c["sequence"]).strip().upper()
            if len(seq) != b_len or seq in seen:
                continue
            hyg = w10.count_seq_hygiene(seq)
            if hyg["hygiene_000_ok"] != 1 or hyg["ala_frac"] > 0.25:
                continue
            seen.add(seq)
            kept += 1
            sol_rows.append(
                {
                    **r,
                    **w10.make_lineage_fields(
                        module_role="M2_A2_MPNN", parent_backbone_id=bb_id, sequence_track="soluble_mpnn",
                        parent_wt_id=bb_id, oracle_seed=s_seed, seq=seq,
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
    w10.write_lineage_tsv(a2_dir / "m2_a2_solmpnn.tsv", sol_rows)
    LOG.info(
        "stage_a2_gen_mpnn DONE: %d BBs generated, %d shortlisted, %d SolubleMPNN seqs",
        len(gate_rows), len(shortlist), len(sol_rows),
    )
    return 0


def cmd_stage_a2_af3(args: argparse.Namespace) -> int:
    """Track A2 (GPU AF3 + CPU ReGlyco on hits): validate `<= 12` SolubleMPNN seqs + `m2_a2_r5_ctl`."""
    run = Path(args.run)
    a2_dir = run / "a2"
    sol_tsv = a2_dir / "m2_a2_solmpnn.tsv"
    sol_rows = gb.read_tsv(sol_tsv) if sol_tsv.exists() else []
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_atoms = cc.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = cs._extract_chain_seq_from_atoms(arm2_atoms, "A")
    sushi4_63_seq = arm2_seq[w10.ARM2_S4_RANGE[0] - 1 : w10.ARM2_S4_RANGE[1]]

    msa_p = Path(args.arm2_msa_json) if args.arm2_msa_json and Path(args.arm2_msa_json).exists() else None
    msa_s4 = hall_pred.extract_msa_fields(msa_p, sushi4_63_seq) if msa_p else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_p, arm2_seq) if msa_p else None
    msa_arm2_cache = {("", arm2_seq): msa_arm2} if msa_arm2 is not None else None

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=(256, 384, 512),
    )

    out_rows: list[dict[str, Any]] = []
    for r in sol_rows[:12]:
        row = _evaluate_m2_candidate_af3(
            design_id=str(r["design_id"]),
            parent_backbone_id=str(r["parent_backbone_id"]),
            parent_wt_id=str(r.get("parent_wt_id") or r["parent_backbone_id"]),
            sequence_track="soluble_mpnn_a2",
            seq=str(r["sequence"]).strip().upper(),
            is_ctl=0,
            af3_root=a2_dir / "af3_val",
            reglyco_pdb_dir=a2_dir / "reglyco_pdbs",
            arm2_seq=arm2_seq,
            sushi4_63_seq=sushi4_63_seq,
            msa_s4=msa_s4,
            msa_arm2_cache=msa_arm2_cache,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
            run_homodimer_if_hit_only=True,
            hit_threshold=0.65,
            extra_fields={"mpnn_conf": r.get("mpnn_conf", ""), "pre_bsa": r.get("sushi4_bsa", "")},
        )
        out_rows.append(row)

    # Mandatory scrambled negative control m2_a2_r5_ctl (is_ctl=1, 0/0/0)
    ctl_src_seq = str(sol_rows[0]["sequence"]).strip().upper() if sol_rows else str(A1_SEEDS[0]["sequence"])
    ctl_src_bb = str(sol_rows[0]["parent_backbone_id"]) if sol_rows else "a2_fallback_bb"
    ctl_seq = make_clean_scrambled_control(ctl_src_seq, "m2_a2_r5_ctl")
    out_rows.append(
        _evaluate_m2_candidate_af3(
            design_id="m2_a2_r5_ctl",
            parent_backbone_id=ctl_src_bb,
            parent_wt_id=ctl_src_bb,
            sequence_track="scrambled_ctl",
            seq=ctl_seq,
            is_ctl=1,
            af3_root=a2_dir / "af3_val",
            reglyco_pdb_dir=a2_dir / "reglyco_pdbs",
            arm2_seq=arm2_seq,
            sushi4_63_seq=sushi4_63_seq,
            msa_s4=msa_s4,
            msa_arm2_cache=msa_arm2_cache,
            full_bare_atoms=full_bare_atoms,
            arm2_atoms=arm2_atoms,
            runner=runner,
            run_homodimer_if_hit_only=True,
            hit_threshold=0.65,
            extra_fields={"mpnn_conf": "", "pre_bsa": ""},
        )
    )

    # CPU ReGlyco on A2 hits (sushi4_ipTM >= 0.65)
    enriched = _run_reglyco_on_m2_rows(
        out_rows,
        rg_dir=a2_dir / "reglyco_out",
        reglyco_bin=args.reglyco_bin,
        reglyco_glycans=args.reglyco_glycans,
        reglyco_cache=args.reglyco_cache,
        jobs=int(args.jobs),
        min_s4_iptm_filter=0.65,
    )
    w10.write_lineage_tsv(a2_dir / "m2_a2_summary.tsv", enriched)
    LOG.info("stage_a2_af3 DONE: %d rows -> %s", len(enriched), a2_dir / "m2_a2_summary.tsv")
    return 0


def cmd_stage_a_combine(args: argparse.Namespace) -> int:
    """Combine A1 + A2 into `m2_recovery_combined.tsv` and `m2_recovery_promoted.tsv` (A1 capped at `<= 2`)."""
    run = Path(args.run)
    a1_p = run / "a1" / "m2_a1_summary.tsv"
    a2_p = run / "a2" / "m2_a2_summary.tsv"
    a1_rows = gb.read_tsv(a1_p) if a1_p.exists() else []
    a2_rows = gb.read_tsv(a2_p) if a2_p.exists() else []
    combined, promoted = build_promoted_m2_table(a1_rows, a2_rows, max_a1_promoted=2)
    w10.write_lineage_tsv(run / "m2_recovery_combined.tsv", combined)
    w10.write_lineage_tsv(run / "m2_recovery_promoted.tsv", promoted)
    LOG.info(
        "stage_a_combine DONE: %d combined, %d promoted -> %s",
        len(combined), len(promoted), run / "m2_recovery_promoted.tsv",
    )
    return 0


def _resolve_b_seed_free_holo(seed_spec: Mapping[str, Any], pilot_dir: Path) -> Path:
    """Locate the free-holo AF3 CIF for a Track B NTF2 seed (`ntf2_04` / `ntf2_05`)."""
    screen_tsv = pilot_dir / "m1v2_af3_screen.tsv"
    if screen_tsv.exists():
        for r in gb.read_tsv(screen_tsv):
            if str(r.get("design_id") or "").strip() == str(seed_spec["source_id"]):
                for col in ("pos_cif", "best_pos_cif", "struct_cif"):
                    raw = str(r.get(col) or "").strip()
                    if raw and Path(raw).exists():
                        return Path(raw)
    for rel_key in ("free_holo_rel", "fallback_packed_rel"):
        cand = pilot_dir / str(seed_spec[rel_key])
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Free-holo CIF not found for {seed_spec['source_id']} under pilot_dir={pilot_dir}"
    )


def cmd_stage_b(args: argparse.Namespace) -> int:
    """Track B (GPU): 2-state M1 whole-enzyme `af3_hall` (4x25 + Step-25 rule) + 3 mandatory controls."""
    run = Path(args.run)
    b_dir = run / "b"
    b_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir = Path(args.pilot_dir)

    fb_seq, s4_crop_seq, fb_msa, s4_msa = _load_factor_c_msas(Path(args.full_bare_json))
    full_bare_atoms = cc.parse_struct_heavy_atoms(Path(args.full_bare_cif))

    gal3c_json = Path(args.gal3c_msa_json)
    if not gal3c_json.exists():
        raise FileNotFoundError(f"Missing real WT Gal-3C MSA JSON: {gal3c_json}")
    gal3c_wt_msa = hall_pred.extract_msa_fields(gal3c_json, cs.GAL3C_C173S_SEQ)
    if len(hall_pred.parse_a3m(gal3c_wt_msa[0])) < 5:
        raise ValueError(f"WT Gal-3C MSA in {gal3c_json} has < 5 sequences")
    gal3c_r186s_msa = patch_gal3c_r186s_msa_fields(gal3c_json)

    seed_by_key = {str(s["seed_key"]): dict(s) for s in B_SEEDS}
    free_holo_by_key: dict[str, Path] = {}
    pocket_excl_by_key: dict[str, list[int]] = {}
    for sk, spec in seed_by_key.items():
        holo_p = _resolve_b_seed_free_holo(spec, pilot_dir)
        free_holo_by_key[sk] = holo_p
        pocket_excl_by_key[sk] = extract_pocket_mask_exclude(holo_p, binder_chain="B", cutoff=5.0)
        LOG.info("Track B seed %s: free_holo=%s, 5A_pocket_excl=%d res", sk, holo_p.name, len(pocket_excl_by_key[sk]))

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=RECOVERY_AF3_BUCKETS,
    )

    # 1. Run 4 x 25-step trajectories
    traj_meta: list[dict[str, Any]] = []
    for tspec in B_TRAJ_SPECS:
        did = str(tspec["design_id"])
        arm = str(tspec["arm"])
        sk = str(tspec["seed_key"])
        sspec = seed_by_key[sk]
        traj_dir = b_dir / "hall" / did
        cfg = build_b_af3_hall_config(
            design_id=did,
            arm=arm,
            binder_seq=str(sspec["sequence"]),
            s4_crop_seq=s4_crop_seq,
            full_bare_json=Path(args.full_bare_json),
            full_bare_cif=Path(args.full_bare_cif),
            out_dir=traj_dir,
            jax_cache_dir=Path(args.jax_cache_dir),
            mcmc_seed=int(tspec["mcmc_seed"]),
            mask_exclude=pocket_excl_by_key[sk] if arm == "B1" else None,
            steps=int(args.b_steps),
        )
        if not (traj_dir / ".done_af3_hall").exists():
            LOG.info("Running Track B af3_hall: %s (%d steps, seed=%d)", did, int(args.b_steps), int(tspec["mcmc_seed"]))
            hall_mcmc.run(cfg, runner=runner)
        else:
            LOG.info("Resuming completed Track B af3_hall: %s", did)
        best_seq, best_met = _best_clean_from_hall_dir(traj_dir, str(sspec["sequence"]))
        traj_meta.append(
            {
                **tspec,
                "parent_backbone_id": str(sspec["parent_backbone_id"]),
                "source_id": str(sspec["source_id"]),
                "traj_dir": traj_dir,
                "cfg": cfg,
                "best_seq": best_seq,
                "best_glyco_iptm": float(best_met.get("glycan_iptm", 0.0)),
                "best_gly_c45": int(best_met.get("glycan_contacts_45", 0)),
            }
        )

    # 2. Step-25 Continuation / Circuit-Breaker Rule (Spec §2)
    n_reach_floor = sum(
        1 for tm in traj_meta if tm["best_glyco_iptm"] >= 0.20 and tm["best_gly_c45"] >= 8
    )
    if n_reach_floor == 0:
        LOG.warning(
            "Track B Step-25 CIRCUIT BREAKER: 0/4 trajectories reached glyco_ipTM>=0.20 & m1_n624_gly_c45>=8; "
            "skipping 60-step continuation."
        )
    elif int(args.b_resume_steps) > int(args.b_steps):
        for tm in traj_meta:
            if 0.25 <= tm["best_glyco_iptm"] < 0.40 and tm["best_gly_c45"] >= 10:
                LOG.info(
                    "Resuming promising Track B trajectory %s to %d steps (step-25 glyco_ipTM=%.3f, c45=%d)",
                    tm["design_id"], int(args.b_resume_steps), tm["best_glyco_iptm"], tm["best_gly_c45"],
                )
                cfg_ext = dict(tm["cfg"])
                cfg_ext["steps"] = int(args.b_resume_steps)
                hall_mcmc.run(cfg_ext, runner=runner)
                tm["best_seq"], best_met = _best_clean_from_hall_dir(tm["traj_dir"], tm["best_seq"])
                tm["best_glyco_iptm"] = float(best_met.get("glycan_iptm", tm["best_glyco_iptm"]))
                tm["best_gly_c45"] = int(best_met.get("glycan_contacts_45", tm["best_gly_c45"]))

    # 3. Orthogonal Evaluation on 4 De Novo Winners + 3 Mandatory Controls
    eval_items: list[dict[str, Any]] = []
    for tm in traj_meta:
        eval_items.append(
            {
                "design_id": tm["design_id"],
                "binder_id": tm["design_id"],
                "parent_backbone_id": tm["parent_backbone_id"],
                "parent_wt_id": tm["source_id"],
                "arm": tm["arm"],
                "sequence_track": f"af3_hall_{tm['arm'].lower()}",
                "sequence": tm["best_seq"],
                "is_ctl": 0,
                "is_wt_lectin": False,
                "binder_msa": None,
                "free_ref_cif": free_holo_by_key[tm["seed_key"]],
            }
        )

    # Mandatory controls (Spec §2)
    eval_items.append(
        {
            "design_id": "WT_LECTIN-Gal3C-C173S",
            "binder_id": "WT_LECTIN-Gal3C-C173S",
            "parent_backbone_id": "WT_LECTIN-Gal3C-C173S",
            "parent_wt_id": "WT_LECTIN-Gal3C-C173S",
            "arm": "POS_CTRL",
            "sequence_track": "wt_lectin_ctrl",
            "sequence": cs.GAL3C_C173S_SEQ,
            "is_ctl": 0,
            "is_wt_lectin": True,
            "binder_msa": gal3c_wt_msa,
            "free_ref_cif": free_holo_by_key["ntf2_04"],
        }
    )
    eval_items.append(
        {
            "design_id": "WT_LECTIN-Gal3C-C173S-R186S",
            "binder_id": "WT_LECTIN-Gal3C-C173S-R186S",
            "parent_backbone_id": "WT_LECTIN-Gal3C-C173S",
            "parent_wt_id": "WT_LECTIN-Gal3C-C173S",
            "arm": "NEG_CTRL_LECTIN",
            "sequence_track": "wt_lectin_neg_ctrl",
            "sequence": cs.GAL3C_C173S_R186S_SEQ,
            "is_ctl": 1,
            "is_wt_lectin": True,
            "binder_msa": gal3c_r186s_msa,
            "free_ref_cif": free_holo_by_key["ntf2_04"],
        }
    )
    eval_items.append(
        {
            "design_id": "ntf2_04_scrambled_ctl",
            "binder_id": "ntf2_04_scrambled_ctl",
            "parent_backbone_id": seed_by_key["ntf2_04"]["parent_backbone_id"],
            "parent_wt_id": seed_by_key["ntf2_04"]["source_id"],
            "arm": "NEG_CTRL_DENOVO",
            "sequence_track": "scrambled_ctl",
            "sequence": make_clean_scrambled_control(seed_by_key["ntf2_04"]["sequence"], "ntf2_04_scrambled_ctl"),
            "is_ctl": 1,
            "is_wt_lectin": False,
            "binder_msa": None,
            "free_ref_cif": free_holo_by_key["ntf2_04"],
        }
    )

    af3_val_dir = b_dir / "af3_val"
    norm_cif_dir = b_dir / "whole_enzyme_cifs"
    norm_cif_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for item in eval_items:
        did = str(item["design_id"])
        b_seq = str(item["sequence"]).strip().upper()
        hyg = w10.count_seq_hygiene(b_seq)

        # (a) Sushi4(549..632) + N624 A3G3F co-fold
        jn_g = f"{did}_sushi4_a3g3f_s1".lower()
        pl_g = m1w.build_target_and_a3g3f_af3_json(
            name=jn_g,
            target_seq=s4_crop_seq,
            anchor_n624_1based=m1w.SUSHI4_CROP_N624_RES,
            binder_seq=b_seq,
            target_msa_fields=s4_msa,
            binder_msa_fields=item["binder_msa"],
            seed=1,
        )
        cp_g, sm_g, cf_g = _run_or_load_af3(runner, af3_val_dir / "sushi4_a3g3f", jn_g, pl_g)
        met = m1w.score_and_normalize_af3_cofold(
            design_id=did,
            context="sushi4_a3g3f",
            raw_cif=cp_g,
            summary=sm_g,
            confidences=cf_g,
            free_ref_cif=item["free_ref_cif"],
            full_bare_atoms=full_bare_atoms,
            out_cif=norm_cif_dir / f"{did}_sushi4_a3g3f.cif",
        )
        glob = cc.compute_globularity_metrics(cc.parse_struct_heavy_atoms(cp_g), chain_id="B")

        # (b) Bare Sushi4 + Apo monomer (for de novo candidates + controls)
        jn_b = f"{did}_bare_sushi4_s1".lower()
        pl_b = hall_pred.build_af3_glyco_json(
            name=jn_b, target_seq=s4_crop_seq, target_n624_1based=m1w.SUSHI4_CROP_N624_RES,
            glycoform=None, binder_seq=b_seq, target_msa_fields=s4_msa, seed=1,
        )
        if item["binder_msa"] is not None:
            for ent in pl_b["sequences"]:
                if "protein" in ent and ent["protein"]["id"] == "B":
                    ent["protein"]["unpairedMsa"] = item["binder_msa"][0]
                    ent["protein"]["pairedMsa"] = item["binder_msa"][1]
                    ent["protein"]["templates"] = item["binder_msa"][2]
        _, sm_b, _ = _run_or_load_af3(runner, af3_val_dir / "bare_sushi4", jn_b, pl_b)
        bare_ip = round(float(gb.extract_af3_chain_iptms(sm_b, bare=True)["glyco_binder_vs_target_iptm"]), 4)

        jn_apo = f"{did}_apo_s1".lower()
        pl_apo = {
            "name": jn_apo,
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "B",
                        "sequence": b_seq,
                        "unpairedMsa": item["binder_msa"][0] if item["binder_msa"] else f">B\n{b_seq}\n",
                        "pairedMsa": item["binder_msa"][1] if item["binder_msa"] else "",
                        "templates": item["binder_msa"][2] if item["binder_msa"] else [],
                    }
                }
            ],
        }
        cp_apo, _, cf_apo = _run_or_load_af3(runner, af3_val_dir / "apo", jn_apo, pl_apo)
        apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)
        apo_rmsd = _compute_apo_ca_rmsd(cp_apo, cp_g, binder_chain="B")
        apo_ok = int(apo_plddt >= 75.0 and apo_rmsd <= 2.0)

        row: dict[str, Any] = {
            **w10.make_lineage_fields(
                module_role="M1_RECOVERY_B",
                parent_backbone_id=str(item["parent_backbone_id"]),
                sequence_track=str(item["sequence_track"]),
                parent_wt_id=str(item["parent_wt_id"]),
                oracle_seed="1",
                seq=b_seq,
            ),
            "design_id": did,
            "binder_id": str(item["binder_id"]),
            "arm": str(item["arm"]),
            "context": "sushi4_a3g3f",
            "is_ctl": int(item["is_ctl"]),
            **hyg,
            **met,
            "bare_sushi4_ipTM": bare_ip,
            "glyco_minus_bare_ipTM": round(float(met["glyco_ipTM"]) - bare_ip, 4),
            "apo_pLDDT": apo_plddt,
            "apo_ca_rmsd": apo_rmsd,
            "apo_monomer_ok": apo_ok,
            **glob,
            "m1_recovery_pass": 0,
            "full994_glyco_ipTM": "",
            "full994_m1_n624_gly_c45": "",
            "full994_m1_other_prot_c45": "",
            "full994_full_bare_clash_3A": "",
            "full994_pass": "",
            "sushi4_a3g3f_cif": str(norm_cif_dir / f"{did}_sushi4_a3g3f.cif"),
            "apo_cif": str(cp_apo),
        }
        row["m1_recovery_pass"] = evaluate_m1_recovery_pass(row)

        # (c) full994_a3g3f co-fold for any candidate passing Sushi4+A3G3F gates
        if int(row["m1_recovery_pass"]) == 1:
            jn_f = f"{did}_full994_a3g3f_s1".lower()
            pl_f = m1w.build_target_and_a3g3f_af3_json(
                name=jn_f,
                target_seq=fb_seq,
                anchor_n624_1based=m1w.FULL_BARE_N624_RES,
                binder_seq=b_seq,
                target_msa_fields=fb_msa,
                binder_msa_fields=None,
                seed=1,
            )
            cp_f, sm_f, cf_f = _run_or_load_af3(runner, af3_val_dir / "full994_a3g3f", jn_f, pl_f)
            f_met = m1w.score_and_normalize_af3_cofold(
                design_id=f"{did}_full994",
                context="full994_a3g3f",
                raw_cif=cp_f,
                summary=sm_f,
                confidences=cf_f,
                free_ref_cif=item["free_ref_cif"],
                full_bare_atoms=full_bare_atoms,
                out_cif=norm_cif_dir / f"{did}_full994_a3g3f.cif",
            )
            row["full994_glyco_ipTM"] = f_met["glyco_ipTM"]
            row["full994_m1_n624_gly_c45"] = f_met["m1_n624_gly_c45"]
            row["full994_m1_other_prot_c45"] = f_met["m1_other_prot_c45"]
            row["full994_full_bare_clash_3A"] = f_met["full_bare_clash_3A"]
            row["full994_pass"] = int(
                float(f_met["glyco_ipTM"]) >= 0.35
                and int(f_met["m1_n624_gly_c45"]) >= 15
                and int(f_met["m1_other_prot_c45"]) <= 10
                and int(f_met["full_bare_clash_3A"]) == 0
            )
        summary_rows.append(row)

    denovo_rows = [r for r in summary_rows if not str(r["design_id"]).upper().startswith("WT_LECTIN")]
    w10.write_lineage_tsv(b_dir / "m1_b_summary.tsv", summary_rows)
    w10.write_lineage_tsv(b_dir / "m1_b_denovo_only.tsv", denovo_rows)
    LOG.info(
        "stage_b DONE: %d summary rows (%d de novo) -> %s",
        len(summary_rows), len(denovo_rows), b_dir / "m1_b_summary.tsv",
    )
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate recovery dry-run tables, timings, and audit results into `recovery_summary.json`."""
    run = Path(args.run)

    def _read(rel: str) -> list[dict[str, str]]:
        p = run / rel
        return gb.read_tsv(p) if p.exists() else []

    a1 = _read("a1/m2_a1_summary.tsv")
    a2 = _read("a2/m2_a2_summary.tsv")
    comb = _read("m2_recovery_combined.tsv")
    prom = _read("m2_recovery_promoted.tsv")
    b_sum = _read("b/m1_b_summary.tsv")
    b_dn = _read("b/m1_b_denovo_only.tsv")

    audits: dict[str, Any] = {}
    for ap in sorted((run / "logs").glob("audit_*.json")) if (run / "logs").exists() else []:
        try:
            audits[ap.stem] = json.loads(ap.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            audits[ap.stem] = {"raw": ap.read_text(encoding="utf-8")[:500]}

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_dir": str(run),
        "track_a1": {
            "n_rows": len(a1),
            "n_pass": sum(1 for r in a1 if _as_int(r.get("m2_recovery_pass")) == 1),
        },
        "track_a2": {
            "n_rows": len(a2),
            "n_pass": sum(1 for r in a2 if _as_int(r.get("m2_recovery_pass")) == 1),
        },
        "track_a_combined": {
            "n_combined": len(comb),
            "n_promoted": len(prom),
            "n_promoted_pass": sum(1 for r in prom if _as_int(r.get("m2_recovery_pass")) == 1),
            "unique_passing_backbones": len(
                {
                    str(r.get("parent_backbone_id") or "")
                    for r in prom
                    if _as_int(r.get("m2_recovery_pass")) == 1 and str(r.get("parent_backbone_id") or "")
                }
            ),
        },
        "track_b": {
            "n_summary_rows": len(b_sum),
            "n_denovo_rows": len(b_dn),
            "n_denovo_pass": sum(1 for r in b_dn if _as_int(r.get("m1_recovery_pass")) == 1),
            "n_full994_pass": sum(1 for r in b_dn if _as_int(r.get("full994_pass")) == 1),
        },
        "argon_audits": audits,
    }
    out_p = run / "recovery_summary.json"
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOG.info("stage_report DONE -> %s", out_p)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default=DEFAULT_RUN_DIR)
    ap.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", default=DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--arm2-a3g3f-cif", default=DEFAULT_ARM2_CIF)
    ap.add_argument("--arm2-msa-json", default=DEFAULT_ARM2_MSA_JSON)
    ap.add_argument("--gal3c-msa-json", default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--pilot-dir", default=DEFAULT_M1V3_PILOT_DIR)
    ap.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    ap.add_argument("--dry-check", action="store_true", help="Verify all seeds, controls, and configs without GPU")

    sub = ap.add_subparsers(dest="cmd")

    p_a1 = sub.add_parser("stage_a1", help="Track A1: 2x50 af3_hall + orthogonal AF3 validation")
    p_a1.add_argument("--a1-steps", type=int, default=50)

    p_a1r = sub.add_parser("stage_a1_reglyco_cpu", help="Track A1 CPU ReGlyco (decoupled background worker)")
    p_a1r.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    p_a1r.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    p_a1r.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    p_a1r.add_argument("--jobs", type=int, default=8)

    p_a2g = sub.add_parser("stage_a2_gen_mpnn", help="Track A2: 65-95 aa crop + 24-BB RFD4 + SolubleMPNN")
    p_a2g.add_argument("--open-seg-min", type=int, default=65)
    p_a2g.add_argument("--open-seg-max", type=int, default=95)
    p_a2g.add_argument("--a2-num-replicates", type=int, default=24)
    p_a2g.add_argument("--a2-batch-size", type=int, default=2)
    p_a2g.add_argument("--a2-seed", type=int, default=3001)
    p_a2g.add_argument("--a2-max-bbs", type=int, default=6)
    p_a2g.add_argument("--min-sushi4-bsa", type=float, default=1100.0)
    p_a2g.add_argument("--rfd4-dir", default=DEFAULT_RFD4_DIR)
    p_a2g.add_argument("--rfd4-gen", default=DEFAULT_RFD4_GEN)
    p_a2g.add_argument("--rfd4-data", default=DEFAULT_RFD4_DATA)
    p_a2g.add_argument("--mpnn-py", default=DEFAULT_MPNN_PY)
    p_a2g.add_argument("--mpnn-dir", default=DEFAULT_MPNN_DIR)
    p_a2g.add_argument("--sol-mpnn-ckpt", default=DEFAULT_SOL_MPNN_CKPT)
    p_a2g.add_argument("--sc-mpnn-ckpt", default=DEFAULT_SC_MPNN_CKPT)

    p_a2a = sub.add_parser("stage_a2_af3", help="Track A2: AF3 validation + CPU ReGlyco on hits")
    p_a2a.add_argument("--reglyco-bin", default=DEFAULT_REGLYCO_BIN)
    p_a2a.add_argument("--reglyco-glycans", default=DEFAULT_REGLYCO_GLYCANS)
    p_a2a.add_argument("--reglyco-cache", default=DEFAULT_REGLYCO_CACHE)
    p_a2a.add_argument("--jobs", type=int, default=8)

    sub.add_parser("stage_a_combine", help="Combine Track A1 + A2 into combined & promoted M2 TSVs")

    p_b = sub.add_parser("stage_b", help="Track B: 2-state M1 whole-enzyme af3_hall + 3 mandatory controls")
    p_b.add_argument("--b-steps", type=int, default=25)
    p_b.add_argument("--b-resume-steps", type=int, default=60)

    sub.add_parser("stage_report", help="Write recovery_summary.json")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(name)s] %(message)s")
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    w10.seed_all(int(args.seed))
    if args.dry_check:
        return cmd_dry_check(args)
    dispatch = {
        "stage_a1": cmd_stage_a1,
        "stage_a1_reglyco_cpu": cmd_stage_a1_reglyco_cpu,
        "stage_a2_gen_mpnn": cmd_stage_a2_gen_mpnn,
        "stage_a2_af3": cmd_stage_a2_af3,
        "stage_a_combine": cmd_stage_a_combine,
        "stage_b": cmd_stage_b,
        "stage_report": cmd_stage_report,
    }
    if not args.cmd or args.cmd not in dispatch:
        ap.error("Specify --dry-check or a stage subcommand")
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
