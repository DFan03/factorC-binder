#!/usr/bin/env python3
"""Mini-Gal3 v2 De Novo + Coiled-Coil C3 Homotrimer Pipeline (RFD4-Proteina v0.0.3 ONLY).

Implements `docs/specs/mini_gal3_v2_spec_2026-12-01.md`:
  - Stage 0 (`.done_stage0`): RFD4-Proteina (`v0.0.3`, ZERO RFD3) configs for `v2_cterm_3h` and
    `v2_split_nc_3h` pinning `1KJL 144–187` (`44 aa`, `C173S` only — 100% intact WT pocket
    `R144/H158/N160/R162/E165/N174/K176/W181/E184/R186`, `0 Cys`, `0 de novo Pro`, `0 His-tag`).
  - Stage 1 (`.done_stage1`): Quantitative hydrophobic-core packing & secondary-structure gate
    (pure-NumPy Shrake-Rupley SASA `probe=1.4 Å`, DSSP-like Ramachandran SS, Rg_norm,
    sheet-to-helix contacts, Cβ burial, exit geometry) + Apo Monomer AF3 JSON builder & scorer.
  - Stage 2 (`.done_stage2`): Coiled-coil C3 bundle attachment (`CC-Tri-32` / `GCN4-pII-31` +
    semi-rigid adapters `GSAA` / `AEAAK` / `GSAAEA`) + 200-step deterministic MCMC sequence
    optimizer over coiled-coil `a/d/e/g` heptad positions + Mandatory Apo 3× Homotrimer AF3
    JSON builder & scorer (`cc_pair_iptm >= 0.65`, `cc_min_pae <= 5.0 Å`, `cc_helix_frac >= 0.85`,
    tip splay `<= 3.0 Å`).
  - Stage 3 (`.done_stage3`): Holo `N624` glycoform-only AF3 JSON builder (`N624-A3G3F` vs
    `N624-A3G0F`, `N624-A3G1F`, `N624-A4G2F_ISO1/2`, ZERO `N523`, ZERO His-tag) formatted
    cleanly as Colab `pool_queue` shard JSONs (`A100 -> L4`, staged under `stage3_colab_queue_specs/`
    without touching `pool_queue/pending/`).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import config as af3h_config, predictor, scoring as af3_scoring, solubility, structure  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_wave12_track3_rfd4_ca2_fixed as rfd4f  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

# ---------------------------------------------------------------------------
# Immutable Motif, Chemistry, Stalk & Gate Constants (Spec 2026-12-01)
# ---------------------------------------------------------------------------
RFD3_BANNED: bool = True
RFD4_VERSION: str = "v0.0.3"

DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2"
DEFAULT_1KJL_PDB = w16.DEFAULT_1KJL_PDB
DEFAULT_GAL3_MSA_JSON = w16.DEFAULT_GAL3_MSA_JSON

AA1_TO_3: dict[str, str] = dict(w16.AA1_TO_3)
AA3_TO_1: dict[str, str] = dict(w16.AA3_TO_1)
SEQUON_RE = re.compile(r"N[^P][ST]")
HYDROPHOBIC_PACKING_AA1: frozenset[str] = frozenset("VILMFYW")

# Frozen 1KJL S3-S6 motif: 144..187 (44 aa), C173S ONLY, 100% WT pocket
GAL3_V2_RANGE: tuple[int, int] = (144, 187)
GAL3_V2_LEN: int = 44
GAL3_V2_1KJL_IDX0_SLICE: tuple[int, int] = (144 - 113, 188 - 113)  # (31, 75) in 138-aa GAL3C_C173S_SEQ
GAL3_V2_WT_C173S_SEQ: str = "RIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
GAL3_V2_NATIVE_PRO_1KJL_RESID: int = 161
GAL3_V2_NATIVE_PRO_1BASED: int = 161 - 144 + 1  # 18 (1-based within S3-S6)
GAL3_V2_WT_POCKET_1KJL_RESIDS: tuple[int, ...] = (144, 158, 160, 162, 165, 174, 176, 181, 184, 186)
GAL3_V2_WT_POCKET_ANCHORS: tuple[tuple[int, str], ...] = (
    (144, "R"),
    (158, "H"),
    (160, "N"),
    (162, "R"),
    (165, "E"),
    (174, "N"),
    (176, "K"),
    (181, "W"),
    (184, "E"),
    (186, "R"),
)
GAL3_V2_FFACE_HYD_1KJL_RESIDS: tuple[int, ...] = (145, 147, 149, 155, 157, 159, 163, 170, 171, 172)
GAL3_V2_FFACE_HYD_LOCAL_IDX0: tuple[int, ...] = tuple(r - 144 for r in GAL3_V2_FFACE_HYD_1KJL_RESIDS)
GAL3_V2_7A_CTL_MUTS_1KJL: dict[int, str] = {
    158: "A",
    160: "A",
    162: "A",
    174: "A",
    181: "A",
    184: "A",
    186: "A",
}

V2_RECIPE_SPECS: dict[str, dict[str, Any]] = {
    "v2_cterm_3h": {
        "recipe_id": "v2_cterm_3h",
        "topology": "cterm_3helix_backing",
        "n_term_range": [0, 0],
        "c_term_range": [64, 88],
        "len_range": [108, 132],
        "cath_label": "3.30.70",
        "pilot_rollouts": 64,
        "dryrun_rollouts": 4,
    },
    "v2_split_nc_3h": {
        "recipe_id": "v2_split_nc_3h",
        "topology": "split_nc_3helix_backing",
        "n_term_range": [24, 38],
        "c_term_range": [38, 48],
        "len_range": [106, 130],
        "cath_label": "3.30.70",
        "pilot_rollouts": 64,
        "dryrun_rollouts": 4,
    },
}

STAGE1_PACKING_GATES: dict[str, float] = {
    "n_backing_helices_min": 2,
    "designed_ss_frac_min": 0.65,
    "helix_frac_designed_min": 0.55,
    "rg_norm_max": 2.35,
    "n_buried_hyd_core_min": 14,
    "hyd_core_frac_min": 0.25,
    "sheet_to_helix_hyd_contacts_min": 18,
    "mean_cb_neighbors_core_min": 11.0,
    "exposed_hyd_patch_frac_max": 0.12,
    "exit_dist_min_A": 18.0,
    "exit_cos_theta_min": 0.30,
}

STAGE1_APO_GATES: dict[str, float] = {
    "apo_plddt_min": 85.0,
    "designed_plddt_min": 82.0,
    "apo_ptm_min": 0.80,
    "motif_ca_rmsd_max_A": 1.0,
    "pocket_heavy_rmsd_max_A": 1.0,
    "pae_designed_to_motif_max_A": 5.5,
}

# Coiled-Coil Stalks & Adapters (Spec Section 5.1, 0 Cys / 0 Pro / 0 sequon)
COILED_COIL_TEMPLATES: dict[str, dict[str, Any]] = {
    "CC-Tri-32": {
        "sequence": "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAA",
        "heptad_phase": 2,  # idx 2=a(I), 5=d(I), 6=e(K), 8=g(E)
    },
    "GCN4-pII-31": {
        "sequence": "RMKQIEDKIEEILSKIYHIENEIARIKKLIG",
        "heptad_phase": 1,  # idx 1=a(M), 4=d(I), 5=e(E), 7=g(K)
    },
}

ADAPTER_SEQS: dict[str, str] = {
    "GSAA": "GSAA",
    "AEAAK": "AEAAK",
    "GSAAEA": "GSAAEA",
}

DEFAULT_CC_HEPTADS: int = 5
SUPPORTED_CC_HEPTADS: tuple[int, ...] = (5, 6)

STAGE2_HOMOTRIMER_GATES: dict[str, float] = {
    "cc_ipsae_min": 0.65,
    "cc_mean_pae_max_A": 5.5,
    "cc_base_pae_max_A": 6.0,
    "cc_plddt_min": 80.0,
    "cc_parallel_dot_min": 0.85,
    "cc_register_shift_max_A": 3.5,
    "cc_helix_frac_min": 0.85,
    "cc_radius_min_A": 5.0,
    "cc_radius_max_A": 7.2,
    "tip_splay_max_A": 3.0,
    "motif_ca_rmsd_max_A": 1.0,
    "inter_head_clash_22A_max": 0,
    "pocket_axis_dot_min": 0.35,
    "pocket_pair_dist_min_A": 14.0,
    "pocket_pair_dist_max_A": 28.0,
    "w181_triangle_asym_max_A": 8.0,
}

STAGE3_POS_SEEDS: tuple[int, ...] = (101, 202, 303)
STAGE3_DECOY_SEEDS: tuple[int, ...] = (101, 202)
STAGE3_GLYCOFORM_STATES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("pos_n624_a3g3f", "A3G3F", STAGE3_POS_SEEDS),
    ("n624_a3g0f", "A3G0F", STAGE3_DECOY_SEEDS),
    ("n624_a3g1f", "A3G1F", STAGE3_DECOY_SEEDS),
    ("n624_a4g2f_iso1", "A4G2F_ISO1", STAGE3_DECOY_SEEDS),
    ("n624_a4g2f_iso2", "A4G2F_ISO2", STAGE3_DECOY_SEEDS),
)
COLAB_WATERFALL_REQUEST: tuple[str, ...] = ("G4", "A100", "L4")

MCMC_ALLOWED_A: tuple[str, ...] = ("I", "V", "L")
MCMC_ALLOWED_D: tuple[str, ...] = ("I", "L", "V")
MCMC_ALLOWED_EG: tuple[str, ...] = ("E", "D", "K", "R", "Q")

# Helical + C3 trimer log-likelihood prior for coiled-coil MCMC
_MPNN_PRIOR_A: dict[str, float] = {"I": 2.4, "L": 1.4, "V": 0.9}
_MPNN_PRIOR_D: dict[str, float] = {"I": 2.1, "L": 2.0, "V": 0.6}
_MPNN_PRIOR_EG: dict[str, float] = {"E": 1.2, "K": 1.2, "R": 1.0, "Q": 0.8, "D": 0.7}
_OPPOSITE_CHARGE: frozenset[tuple[str, str]] = frozenset(
    {("E", "K"), ("E", "R"), ("D", "K"), ("D", "R"), ("K", "E"), ("K", "D"), ("R", "E"), ("R", "D")}
)
_SAME_CHARGE: frozenset[tuple[str, str]] = frozenset(
    {("E", "E"), ("E", "D"), ("D", "E"), ("D", "D"), ("K", "K"), ("K", "R"), ("R", "K"), ("R", "R")}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, indent=indent) + "\n" if indent else json.dumps(payload, separators=(",", ":")) + "\n"
    path.write_text(txt, encoding="utf-8")
    return path


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    return path


def _done_flag(out_dir: Path, stage_name: str) -> Path:
    return Path(out_dir) / f".done_{stage_name}"


def _stage_is_done(out_dir: Path, stage_name: str, *, force: bool = False) -> bool:
    return (not force) and _done_flag(out_dir, stage_name).exists()


def _mark_stage_done(out_dir: Path, stage_name: str, meta: Mapping[str, Any] | None = None) -> Path:
    flag = _done_flag(out_dir, stage_name)
    payload = {"stage": stage_name, "completed_utc": _utc_now(), **(dict(meta) if meta else {})}
    return _write_json(flag, payload)


# ---------------------------------------------------------------------------
# Sequence Hygiene & Frozen WT 144-187 Motif Verification
# ---------------------------------------------------------------------------
def check_v2_sequence_hygiene(
    seq: str,
    *,
    label: str = "mini_gal3_v2",
    native_pro_positions_1based: Sequence[int] = (),
) -> dict[str, Any]:
    """Enforce `0 Cys`, `0 de novo Pro`, `0 N-X-S/T sequon`, and `0 His-tag` (`HHHH`)."""
    s = str(seq).strip().upper()
    if not s or any(ch not in AA1_TO_3 for ch in s):
        raise ValueError(f"{label}: invalid or empty sequence {s!r}")
    base = w16.check_wave16_sequence_hygiene(
        s,
        label=label,
        native_pro_positions_1based=native_pro_positions_1based,
    )
    has_his_tag = "HHHH" in s
    hygiene_ok = bool(base["hygiene_ok"] and not has_his_tag)
    return {**base, "has_his_tag": has_his_tag, "hygiene_ok": hygiene_ok}


def verify_v2_wt_motif_in_seq(seq: str, *, label: str = "mini_gal3_v2") -> dict[str, Any]:
    """Verify exact WT `1KJL 144–187` (`C173S` only, `R144`..`R186` intact) and sequence hygiene."""
    s = str(seq).strip().upper()
    n_hits = s.count(GAL3_V2_WT_C173S_SEQ)
    if n_hits != 1:
        raise ValueError(
            f"{label}: expected exactly 1 intact WT 144–187 motif ({GAL3_V2_WT_C173S_SEQ}), found {n_hits}"
        )
    s36_idx0 = s.index(GAL3_V2_WT_C173S_SEQ)
    s36_slice = s[s36_idx0 : s36_idx0 + GAL3_V2_LEN]
    for kjl_resid, expected_aa in GAL3_V2_WT_POCKET_ANCHORS:
        local_idx0 = kjl_resid - GAL3_V2_RANGE[0]
        if s36_slice[local_idx0] != expected_aa:
            raise ValueError(
                f"{label}: WT pocket anchor mismatch at 1KJL {kjl_resid}: "
                f"expected {expected_aa}, got {s36_slice[local_idx0]}"
            )
    if s36_slice[173 - 144] != "S":
        raise ValueError(f"{label}: C173S missing at 1KJL 173")

    nat_pro = (s36_idx0 + GAL3_V2_NATIVE_PRO_1BASED,)
    hyg = check_v2_sequence_hygiene(s, label=label, native_pro_positions_1based=nat_pro)
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{label}: sequence hygiene violation: {hyg}")
    return {
        "s36_start_idx0": s36_idx0,
        "native_pro_positions_1based": list(nat_pro),
        "hygiene": hyg,
    }


# ---------------------------------------------------------------------------
# Stage 0: 1KJL 144-187 Motif Extraction & RFD4-Proteina v0.0.3 Configs
# ---------------------------------------------------------------------------
def extract_1kjl_v2_motif_and_gal(
    *,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    include_leaving_o1: bool = True,
) -> dict[str, Any]:
    """Extract `1KJL` `144–187` (`44 aa`, `C173S` ONLY, 100% WT pocket) + `GAL` (`12` heavy atoms)."""
    cx = structure.load_structure(pdb_1kjl, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    ch_a = cx.all_chains["A"]
    ch_b = cx.all_chains["B"]

    lo, hi = GAL3_V2_RANGE
    raw_res = w16._collect_clean_chain_residues(ch_a, lo=lo, hi=hi, strip_oxt=True)
    if len(raw_res) != GAL3_V2_LEN:
        raise ValueError(f"Expected {GAL3_V2_LEN} residues in 1KJL {lo}..{hi}, got {len(raw_res)}")

    rids = [r[0] for r in raw_res]
    by_160 = {an: xyz for _, an, xyz in raw_res[rids.index(160)][2]}
    by_161 = {an: xyz for _, an, xyz in raw_res[rids.index(161)][2]}
    p161_omega = w16._dihedral_deg(by_160["CA"], by_160["C"], by_161["N"], by_161["CA"])
    if abs(p161_omega) < 120.0:
        raise RuntimeError(f"Expected trans-Pro161 in 1KJL 144-187, got cis omega={p161_omega:.2f}")

    motif_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for rnum, comp, atoms_r in raw_res:
        if rnum == 173:
            motif_res.append((rnum, "SER", w16._mutate_residue_atoms(atoms_r, "SER")))
        else:
            motif_res.append((rnum, comp, atoms_r))

    seq = "".join(AA3_TO_1[comp] for _, comp, _ in motif_res)
    if seq != GAL3_V2_WT_C173S_SEQ:
        raise ValueError(f"1KJL 144-187 sequence mismatch: {seq} != {GAL3_V2_WT_C173S_SEQ}")
    motif_check = verify_v2_wt_motif_in_seq(seq, label="1kjl_v2_144_187")

    nag_atoms = {
        str(ch_b.atom_names[i]).strip(): np.asarray(ch_b.xyz[i], dtype=np.float64)
        for i in np.nonzero(ch_b.atom_res == 0)[0]
    }
    gal_atoms: list[tuple[str, str, np.ndarray]] = []
    gal_by_name: dict[str, np.ndarray] = {}
    for i in np.nonzero(ch_b.atom_res == 1)[0]:
        el = str(ch_b.elements[i]).strip().upper()
        an = str(ch_b.atom_names[i]).strip()
        xyz = np.asarray(ch_b.xyz[i], dtype=np.float64)
        gal_atoms.append((el, an, xyz))
        gal_by_name[an] = xyz
    if include_leaving_o1 and "O1" not in gal_by_name and "C1" in gal_by_name and "O4" in nag_atoms:
        vec = nag_atoms["O4"] - gal_by_name["C1"]
        o1_xyz = gal_by_name["C1"] + (1.420 / max(1e-8, float(np.linalg.norm(vec)))) * vec
        gal_atoms.append(("O", "O1", o1_xyz))

    ca_xyz = np.asarray(
        [dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in motif_res],
        dtype=np.float64,
    )
    ff_cb_pts = []
    ff_ca_pts = []
    for rnum, _comp, atoms in motif_res:
        if rnum in GAL3_V2_FFACE_HYD_1KJL_RESIDS:
            amap = {an: xyz for _, an, xyz in atoms}
            if "CA" in amap:
                ff_ca_pts.append(amap["CA"])
            if "CB" in amap:
                ff_cb_pts.append(amap["CB"])
    ff_ca_arr = np.asarray(ff_ca_pts, dtype=np.float64)
    ff_cb_arr = np.asarray(ff_cb_pts, dtype=np.float64)
    n_fface = ff_cb_arr.mean(axis=0) - ff_ca_arr.mean(axis=0)
    n_fface /= max(1e-8, float(np.linalg.norm(n_fface)))

    return {
        "sequence": seq,
        "motif_range": list(GAL3_V2_RANGE),
        "wt_pocket_residues": [f"{aa}{r}" for r, aa in GAL3_V2_WT_POCKET_ANCHORS],
        "residues": motif_res,
        "ca_xyz": ca_xyz,
        "gal_atoms": gal_atoms,
        "gal_c4_xyz": np.asarray(gal_by_name["C4"], dtype=np.float64),
        "fface_outward_normal": n_fface,
        "p161_omega_deg": round(float(p161_omega), 2),
        "n_metals": 0,
        "n_cis_pro": 0,
        "hygiene": motif_check["hygiene"],
    }


def prepare_v2_rfd4_recipes(
    *,
    out_dir: Path,
    n_per_recipe: int = 64,
    batch_size: int = 8,
    seed: int = 20261201,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    rfd4_gen: Path = w16.DEFAULT_RFD4_GEN,
    gpu_lock_path: Path | None = w16.DEFAULT_GPU_LOCK_PATH,
) -> dict[str, Any]:
    """Build Stage 0 RFD4-Proteina v0.0.3 configs for `v2_cterm_3h` and `v2_split_nc_3h` (ZERO RFD3)."""
    out_dir = Path(out_dir)
    rfd4_dir = out_dir / "stage0_rfd4_inputs"
    rfd4_dir.mkdir(parents=True, exist_ok=True)

    motif = extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=True)
    motif_res = motif["residues"]
    gal_atoms = motif["gal_atoms"]
    b_seq_1based = [(i + 1, comp, atoms) for i, (_r, comp, atoms) in enumerate(motif_res)]

    recipes: dict[str, dict[str, Any]] = {}
    recipe_order = ("v2_cterm_3h", "v2_split_nc_3h")
    for idx_r, rid in enumerate(recipe_order):
        spec = V2_RECIPE_SPECS[rid]
        raw_cif = rfd4_dir / f"raw_{rid}.cif"
        ann_cif = rfd4_dir / f"ann_{rid}.cif"
        author_py = rfd4_dir / f"author_{rid}.py"
        spec_yaml = rfd4_dir / f"spec_{rid}.yaml"
        cmd_json = rfd4_dir / f"rfd4_cmd_{rid}.json"

        raw_meta = w16._write_raw_wave16_cif(
            raw_cif,
            protein_chains=[("B", b_seq_1based)],
            ligand_chains=[("G", "GAL", gal_atoms)],
            include_a3g3f_struct_conn=False,
        )

        if rid == "v2_cterm_3h":
            exp_segs = [
                {
                    "new_chain": False,
                    "anchor_chain": "B",
                    "anchor_resid": GAL3_V2_LEN,
                    "insert_before": False,
                    "seg_min": int(spec["c_term_range"][0]),
                    "seg_max": int(spec["c_term_range"][1]),
                    "force_helix": True,
                }
            ]
        else:
            # Insert C-term after resid 44 FIRST, then N-term before resid 1 so label_seq_ids stay valid
            exp_segs = [
                {
                    "new_chain": False,
                    "anchor_chain": "B",
                    "anchor_resid": GAL3_V2_LEN,
                    "insert_before": False,
                    "seg_min": int(spec["c_term_range"][0]),
                    "seg_max": int(spec["c_term_range"][1]),
                    "force_helix": True,
                },
                {
                    "new_chain": False,
                    "anchor_chain": "B",
                    "anchor_resid": 1,
                    "insert_before": True,
                    "seg_min": int(spec["n_term_range"][0]),
                    "seg_max": int(spec["n_term_range"][1]),
                    "force_helix": True,
                },
            ]

        author_py.write_text(
            w16.build_wave16_atomworks_author_script(
                raw_cif=raw_cif,
                out_annotated_cif=ann_cif,
                expandable_segments=exp_segs,
                hotspots_chain_a_seq_resids=(),
                cath_by_chain={"B": str(spec["cath_label"])},
                forbid_cys_pro_on_expandable=True,
            ),
            encoding="utf-8",
        )
        spec_yaml.write_text(f"{rid}:\n  input: {ann_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

        rfd4_out = out_dir / "stage0_rfd4_out" / rid
        rfd4_cmd = w16.build_wave16_rfd4_generate_cmd(
            spec_yaml=spec_yaml,
            out_dir=rfd4_out,
            run_name=rid,
            n_designs=int(n_per_recipe),
            batch_size=int(batch_size),
            seed=int(seed) + idx_r * 100,
            rfd4_gen=rfd4_gen,
            gpu_lock_path=gpu_lock_path,
        )
        if any("rfd3" in str(tok).lower() for tok in rfd4_cmd):
            raise RuntimeError(f"RFD3 is permanently banned in Mini-Gal3 v2: {rfd4_cmd}")
        _write_json(
            cmd_json,
            {
                "recipe_id": rid,
                "generator": "RFD4-Proteina",
                "rfd4_version": RFD4_VERSION,
                "rfd3_banned": True,
                "n_designs": int(n_per_recipe),
                "batch_size": int(batch_size),
                "seed": int(seed) + idx_r * 100,
                "cmd": rfd4_cmd,
                "env": rfd4f.build_rfd4_runtime_env(),
            },
        )

        recipes[rid] = {
            "recipe_id": rid,
            "generator": "RFD4-Proteina",
            "rfd4_version": RFD4_VERSION,
            "topology": spec["topology"],
            "gal3_mutant": "WT",
            "motif_range": list(GAL3_V2_RANGE),
            "motif_len": GAL3_V2_LEN,
            "motif_s3_s6_seq": motif["sequence"],
            "wt_pocket_residues": motif["wt_pocket_residues"],
            "has_covalent_links": False,
            "design_chain": "B",
            "ligand_chain": "G",
            "n_gal_heavy_atoms": len(gal_atoms),
            "expandable_segments": exp_segs,
            "len_range": list(spec["len_range"]),
            "n_designs": int(n_per_recipe),
            "batch_size": int(batch_size),
            "raw_cif": str(raw_cif),
            "annotated_cif": str(ann_cif),
            "author_script": str(author_py),
            "spec_yaml": str(spec_yaml),
            "cmd_json": str(cmd_json),
            "rfd4_out_dir": str(rfd4_out),
            "rfd4_cmd": rfd4_cmd,
            "raw_meta": raw_meta,
        }

    manifest = {
        "pipeline": "mini_gal3_v2",
        "generated_utc": _utc_now(),
        "rfd3_banned": RFD3_BANNED,
        "rfd4_version": RFD4_VERSION,
        "motif_range": list(GAL3_V2_RANGE),
        "motif_seq": motif["sequence"],
        "wt_pocket_residues": motif["wt_pocket_residues"],
        "n_per_recipe": int(n_per_recipe),
        "total_rollouts": int(n_per_recipe) * len(recipes),
        "recipes": recipes,
    }
    manifest_path = _write_json(out_dir / "v2_rfd4_manifest.json", manifest)
    return {**manifest, "manifest_json": str(manifest_path)}


def validate_v2_rfd4_cifs(
    recipes: Mapping[str, Mapping[str, Any]],
    *,
    rfd4_py: Path = w16.DEFAULT_RFD4_PY,
    rfd4_dir: Path = w16.DEFAULT_RFD4_DIR,
    rfd4_data: Path = w16.DEFAULT_RFD4_DATA,
    check_script: Path = w16.DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = w16.DEFAULT_INSPECT_SCRIPT,
    verify_dataloader: bool = True,
    runner: Any = subprocess.run,
) -> dict[str, Any]:
    """Run AtomWorks authoring + `check_annotated_cif.py` + `inspect_cif.py` + CPU dataloader check."""
    return w16.author_and_validate_wave16_rfd4_cifs(
        recipes,
        rfd4_py=rfd4_py,
        rfd4_dir=rfd4_dir,
        rfd4_data=rfd4_data,
        check_script=check_script,
        inspect_script=inspect_script,
        verify_dataloader=verify_dataloader,
        runner=runner,
    )


# ---------------------------------------------------------------------------
# Stage 1: Quantitative Hydrophobic-Core Packing Gate & Apo Monomer AF3
# ---------------------------------------------------------------------------
def _assign_residue_ss(ch: structure.ChainAtoms) -> list[str]:
    """Assign per-residue secondary structure ('H', 'E', 'L') via Ramachandran phi/psi (with CA fallback)."""
    n_res = int(ch.n_res)
    if n_res <= 0:
        return []
    n_pts = [ch._atom_coord(i, "N") for i in range(n_res)]
    ca_pts = [ch._atom_coord(i, "CA") for i in range(n_res)]
    c_pts = [ch._atom_coord(i, "C") for i in range(n_res)]
    has_bb = sum(
        1 for i in range(n_res) if n_pts[i] is not None and ca_pts[i] is not None and c_pts[i] is not None
    ) >= max(1, int(0.8 * n_res))

    ss_codes: list[str] = []
    if has_bb:
        for i in range(n_res):
            if n_pts[i] is None or ca_pts[i] is None or c_pts[i] is None:
                ss_codes.append("L")
                continue
            phi = (
                w16._dihedral_deg(c_pts[i - 1], n_pts[i], ca_pts[i], c_pts[i])
                if i > 0 and c_pts[i - 1] is not None
                else -65.0
            )
            psi = (
                w16._dihedral_deg(n_pts[i], ca_pts[i], c_pts[i], n_pts[i + 1])
                if i + 1 < n_res and n_pts[i + 1] is not None
                else -40.0
            )
            if -120.0 <= phi <= -25.0 and -80.0 <= psi <= 15.0:
                ss_codes.append("H")
            elif -175.0 <= phi <= -60.0 and (65.0 <= psi <= 180.0 or -180.0 <= psi <= -140.0):
                ss_codes.append("E")
            else:
                ss_codes.append("L")
        return ss_codes

    ca_arr = np.asarray([p if p is not None else np.zeros(3) for p in ca_pts], dtype=np.float64)
    for i in range(n_res):
        d2 = float(np.linalg.norm(ca_arr[i + 2] - ca_arr[i])) if i + 2 < n_res else 0.0
        d3 = float(np.linalg.norm(ca_arr[i + 3] - ca_arr[i])) if i + 3 < n_res else 0.0
        if 4.7 <= d2 <= 5.9 and 4.5 <= d3 <= 6.2:
            ss_codes.append("H")
        elif 6.0 <= d2 <= 7.5 and 8.8 <= d3 <= 11.5:
            ss_codes.append("E")
        else:
            ss_codes.append("L")
    return ss_codes


def _contiguous_runs(ss_codes: Sequence[str], target: str, min_len: int, allowed_set: set[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    cur: list[int] = []
    for i, code in enumerate(ss_codes):
        if i in allowed_set and code == target:
            cur.append(i)
        else:
            if len(cur) >= min_len:
                runs.append(cur)
            cur = []
    if len(cur) >= min_len:
        runs.append(cur)
    return runs


def _compute_residue_rasa(ch: structure.ChainAtoms, seq: str) -> np.ndarray:
    """Compute per-residue relative SASA (`atom_sasa` Shrake-Rupley `probe=1.4 Å` / Tien `MAX_ASA`)."""
    n_res = int(ch.n_res)
    if n_res == 0 or len(ch.xyz) == 0:
        return np.zeros(n_res, dtype=np.float64)
    radii = np.array([solubility.VDW.get(str(e).strip().upper(), 1.70) for e in ch.elements], dtype=np.float64)
    atom_sa = solubility.atom_sasa(ch.xyz, radii, probe=1.4)
    rasa = np.zeros(n_res, dtype=np.float64)
    for ri in range(n_res):
        res_sasa = float(atom_sa[ch.atom_res == ri].sum())
        max_a = float(solubility.MAX_ASA.get(seq[ri], 200.0))
        rasa[ri] = res_sasa / max_a
    return rasa


def _resolve_exit_reference(
    ch: structure.ChainAtoms,
    cx: structure.ComplexCoords,
    s36_idx0: int,
    *,
    gal_chain: str = "G",
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(gal_c4_xyz, fface_outward_normal)` in `ch` coordinate frame."""
    ff_idx = [s36_idx0 + off for off in GAL3_V2_FFACE_HYD_LOCAL_IDX0 if (s36_idx0 + off) < ch.n_res]
    ff_ca = [ch._atom_coord(i, "CA") for i in ff_idx]
    ff_cb = [ch._atom_coord(i, "CB") for i in ff_idx]
    ff_ca = [p for p in ff_ca if p is not None]
    ff_cb = [p for p in ff_cb if p is not None]
    n_fface: np.ndarray | None = None
    if ff_ca and ff_cb:
        v = np.asarray(ff_cb, dtype=np.float64).mean(axis=0) - np.asarray(ff_ca, dtype=np.float64).mean(axis=0)
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            n_fface = v / nv

    gch = cx.all_chains.get(gal_chain)
    if gch is not None and gch.n_res > 0:
        c4 = gch._atom_coord(0, "C4")
        if c4 is not None:
            if n_fface is None:
                s36_ca = np.asarray(
                    [ch._atom_coord(s36_idx0 + k, "CA") for k in range(GAL3_V2_LEN)],
                    dtype=np.float64,
                )
                v = s36_ca.mean(axis=0) - np.asarray(c4, dtype=np.float64)
                n_fface = v / max(1e-8, float(np.linalg.norm(v)))
            return np.asarray(c4, dtype=np.float64), n_fface

    # Project 1KJL GAL:C4 and F-face outward normal via Kabsch alignment of S3-S6 CA
    if Path(pdb_1kjl).exists():
        motif = extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=False)
        ch_s36_ca = np.asarray(
            [ch._atom_coord(s36_idx0 + k, "CA") for k in range(GAL3_V2_LEN)],
            dtype=np.float64,
        )
        rot, mc, tc = structure.kabsch_align(motif["ca_xyz"], ch_s36_ca)
        gal_c4_proj = (motif["gal_c4_xyz"] - mc) @ rot + tc
        if n_fface is None:
            n_fface = motif["fface_outward_normal"] @ rot
            n_fface /= max(1e-8, float(np.linalg.norm(n_fface)))
        return gal_c4_proj, n_fface

    s36_ca = np.asarray(
        [ch._atom_coord(s36_idx0 + k, "CA") for k in range(GAL3_V2_LEN)],
        dtype=np.float64,
    )
    if n_fface is None:
        n_fface = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return s36_ca.mean(axis=0) - 4.4 * n_fface, n_fface


def evaluate_v2_stage1_packing(
    struct_path: Path,
    *,
    chain_id: str = "B",
    designed_idx: Sequence[int] | None = None,
    gal_chain: str = "G",
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gates: Mapping[str, float] = STAGE1_PACKING_GATES,
) -> dict[str, Any]:
    """Compute Stage 1 quantitative hydrophobic-core packing & SS metrics (Spec Section 4)."""
    cx = structure.load_structure(struct_path, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains.get(chain_id)
    if ch is None or ch.n_res == 0:
        raise ValueError(f"Missing chain {chain_id!r} in {struct_path}")
    seq = "".join(AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    if "X" in seq:
        raise ValueError(f"{struct_path}: unknown residue in chain {chain_id}")
    motif_meta = verify_v2_wt_motif_in_seq(seq, label=Path(struct_path).stem)
    s36_idx0 = int(motif_meta["s36_start_idx0"])
    frozen_set = set(range(s36_idx0, s36_idx0 + GAL3_V2_LEN))
    if designed_idx is None:
        des_idx = [i for i in range(ch.n_res) if i not in frozen_set]
    else:
        des_idx = sorted({int(i) for i in designed_idx if 0 <= int(i) < ch.n_res})
    des_set = set(des_idx)

    ca_pts = ch.ca_coords()
    if len(ca_pts) != ch.n_res:
        raise ValueError(f"{struct_path}: incomplete CA trace ({len(ca_pts)} != {ch.n_res})")
    rg = float(np.sqrt(np.mean(np.sum((ca_pts - ca_pts.mean(axis=0)) ** 2, axis=1))))
    rg_norm = rg / (2.2 * (float(ch.n_res) ** 0.38))

    ss_codes = _assign_residue_ss(ch)
    backing_helices = _contiguous_runs(ss_codes, "H", 10, des_set)
    helix_runs_5 = _contiguous_runs(ss_codes, "H", 5, des_set)
    sheet_runs_3 = _contiguous_runs(ss_codes, "E", 3, des_set)
    helix_res_des = {i for run in helix_runs_5 for i in run}
    ss_res_des = helix_res_des | {i for run in sheet_runs_3 for i in run}
    n_des = max(1, len(des_idx))
    designed_ss_frac = float(len(ss_res_des)) / float(n_des) if des_idx else 0.0
    helix_frac_designed = float(len(helix_res_des)) / float(n_des) if des_idx else 0.0

    rasa = _compute_residue_rasa(ch, seq)
    buried_idx = [i for i in range(ch.n_res) if rasa[i] < 0.15]
    buried_hyd_idx = [i for i in buried_idx if seq[i] in HYDROPHOBIC_PACKING_AA1]
    n_buried_hyd_core = len(buried_hyd_idx)
    hyd_core_frac = float(n_buried_hyd_core) / float(len(buried_idx)) if buried_idx else 0.0

    # Heavy-atom contacts (<= 4.5 A) between S3-S6 F-face hydrophobics and de novo helices
    ff_res_idx = [s36_idx0 + off for off in GAL3_V2_FFACE_HYD_LOCAL_IDX0 if (s36_idx0 + off) < ch.n_res]
    ff_xyz_list = [ch.xyz[ch.atom_res == ri] for ri in ff_res_idx if len(ch.xyz[ch.atom_res == ri]) > 0]
    hlx_xyz_list = [ch.xyz[ch.atom_res == ri] for ri in sorted(helix_res_des) if len(ch.xyz[ch.atom_res == ri]) > 0]
    sheet_to_helix_hyd_contacts = 0
    if ff_xyz_list and hlx_xyz_list:
        ff_xyz = np.vstack(ff_xyz_list)
        hlx_xyz = np.vstack(hlx_xyz_list)
        dmat = np.linalg.norm(ff_xyz[:, None, :] - hlx_xyz[None, :, :], axis=-1)
        sheet_to_helix_hyd_contacts = int(np.sum(dmat <= 4.5))

    # Mean CB neighbors within 8.0 A for buried core residues (rASA < 0.15)
    cb_pts = ch.cb_or_ca_coords()
    cb_dmat = np.linalg.norm(cb_pts[:, None, :] - cb_pts[None, :, :], axis=-1)
    if buried_idx:
        nbr_counts = [
            int(np.sum((cb_dmat[ri] <= 8.0) & (np.arange(ch.n_res) != ri)))
            for ri in buried_idx
        ]
        mean_cb_neighbors_core = float(np.mean(nbr_counts))
    else:
        mean_cb_neighbors_core = 0.0

    # Exposed hydrophobic patch fraction among surface (rASA >= 0.35) de novo residues
    surf_des_idx = [i for i in des_idx if rasa[i] >= 0.35]
    if surf_des_idx:
        n_surf_hyd = sum(1 for i in surf_des_idx if seq[i] in HYDROPHOBIC_PACKING_AA1)
        exposed_hyd_patch_frac = float(n_surf_hyd) / float(len(surf_des_idx))
    else:
        exposed_hyd_patch_frac = 0.0

    # Exit geometry: d(C_term_CA, GAL:C4) >= 18.0 A and cos(theta_exit) >= 0.30
    gal_c4, n_fface = _resolve_exit_reference(ch, cx, s36_idx0, gal_chain=gal_chain, pdb_1kjl=pdb_1kjl)
    c_term_ca = ca_pts[-1]
    s36_ca_mean = ca_pts[s36_idx0 : s36_idx0 + GAL3_V2_LEN].mean(axis=0)
    exit_dist_A = float(np.linalg.norm(c_term_ca - gal_c4))
    exit_vec = c_term_ca - s36_ca_mean
    exit_norm = float(np.linalg.norm(exit_vec))
    exit_cos_theta = float(np.dot(exit_vec / exit_norm, n_fface)) if exit_norm > 1e-6 else 0.0

    reject_reasons: list[str] = []
    if len(backing_helices) < int(gates["n_backing_helices_min"]):
        reject_reasons.append(f"n_backing_helices={len(backing_helices)}<{int(gates['n_backing_helices_min'])}")
    if designed_ss_frac < float(gates["designed_ss_frac_min"]):
        reject_reasons.append(f"designed_ss_frac={designed_ss_frac:.3f}<{gates['designed_ss_frac_min']}")
    if helix_frac_designed < float(gates["helix_frac_designed_min"]):
        reject_reasons.append(f"helix_frac_designed={helix_frac_designed:.3f}<{gates['helix_frac_designed_min']}")
    if rg_norm > float(gates["rg_norm_max"]):
        reject_reasons.append(f"rg_norm={rg_norm:.3f}>{gates['rg_norm_max']}")
    if n_buried_hyd_core < int(gates["n_buried_hyd_core_min"]):
        reject_reasons.append(f"n_buried_hyd_core={n_buried_hyd_core}<{int(gates['n_buried_hyd_core_min'])}")
    if hyd_core_frac < float(gates["hyd_core_frac_min"]):
        reject_reasons.append(f"hyd_core_frac={hyd_core_frac:.3f}<{gates['hyd_core_frac_min']}")
    if sheet_to_helix_hyd_contacts < int(gates["sheet_to_helix_hyd_contacts_min"]):
        reject_reasons.append(
            f"sheet_to_helix_hyd_contacts={sheet_to_helix_hyd_contacts}<{int(gates['sheet_to_helix_hyd_contacts_min'])}"
        )
    if mean_cb_neighbors_core < float(gates["mean_cb_neighbors_core_min"]):
        reject_reasons.append(f"mean_cb_neighbors_core={mean_cb_neighbors_core:.2f}<{gates['mean_cb_neighbors_core_min']}")
    if exposed_hyd_patch_frac > float(gates["exposed_hyd_patch_frac_max"]):
        reject_reasons.append(f"exposed_hyd_patch_frac={exposed_hyd_patch_frac:.3f}>{gates['exposed_hyd_patch_frac_max']}")
    if exit_dist_A < float(gates["exit_dist_min_A"]):
        reject_reasons.append(f"exit_dist_A={exit_dist_A:.2f}<{gates['exit_dist_min_A']}")
    if exit_cos_theta < float(gates["exit_cos_theta_min"]):
        reject_reasons.append(f"exit_cos_theta={exit_cos_theta:.3f}<{gates['exit_cos_theta_min']}")

    return {
        "struct_path": str(struct_path),
        "chain_id": chain_id,
        "seq_len": ch.n_res,
        "n_designed_res": len(des_idx),
        "n_backing_helices": len(backing_helices),
        "designed_ss_frac": round(designed_ss_frac, 4),
        "helix_frac_designed": round(helix_frac_designed, 4),
        "rg_A": round(rg, 3),
        "rg_norm": round(rg_norm, 4),
        "n_buried_total": len(buried_idx),
        "n_buried_hyd_core": n_buried_hyd_core,
        "hyd_core_frac": round(hyd_core_frac, 4),
        "sheet_to_helix_hyd_contacts": sheet_to_helix_hyd_contacts,
        "mean_cb_neighbors_core": round(mean_cb_neighbors_core, 3),
        "exposed_hyd_patch_frac": round(exposed_hyd_patch_frac, 4),
        "exit_dist_A": round(exit_dist_A, 3),
        "exit_cos_theta": round(exit_cos_theta, 4),
        "packing_pass": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
    }


def _build_v2_block_diagonal_msa(
    *,
    full_seq: str,
    s36_start_idx0: int,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    mask_local_idx0: Sequence[int] = (),
    max_homologs: int = 512,
) -> str:
    """Build block-diagonal unpaired MSA (`pairedMsa=''`) placing `1KJL 144–187` slice `[31:75]` at exact columns."""
    base_a3m, _ = w14b._load_validated_unpaired_msa(
        gal3_msa_json, w14b.GAL3C_C173S_SEQ, min_homologs=100, label="1KJL_V2_144_187"
    )
    entries = predictor.parse_a3m(base_a3m)[1:]
    if max_homologs > 0 and len(entries) > int(max_homologs):
        idx_sel = np.linspace(0, len(entries) - 1, int(max_homologs), dtype=int)
        entries = [entries[int(i)] for i in idx_sel]

    lo, hi = GAL3_V2_1KJL_IDX0_SLICE
    total_len = len(full_seq)
    left_pad = "-" * int(s36_start_idx0)
    right_pad = "-" * (total_len - int(s36_start_idx0) - GAL3_V2_LEN)
    mask_set = {int(i) for i in mask_local_idx0 if 0 <= int(i) < GAL3_V2_LEN}

    lines = [">query", full_seq]
    for i, (_hdr, raw_row) in enumerate(entries):
        cols = "".join(ch for ch in raw_row if not ch.islower())
        if len(cols) != len(w14b.GAL3C_C173S_SEQ):
            continue
        sl = list(cols[lo:hi])
        for m_i in mask_set:
            sl[m_i] = "-"
        lines.append(f">v2_s36_{i}")
        lines.append(left_pad + "".join(sl) + right_pad)
    return "\n".join(lines) + "\n"


def build_v2_stage1_apo_monomer_af3_json(
    *,
    cand_id: str,
    sequence: str,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Build Stage 1 Apo Monomer AF3 JSON (`N_MSA=1` de novo + unmasked WT `1KJL 144–187` block MSA)."""
    seq = str(sequence).strip().upper()
    meta = verify_v2_wt_motif_in_seq(seq, label=cand_id)
    unp = _build_v2_block_diagonal_msa(
        full_seq=seq,
        s36_start_idx0=int(meta["s36_start_idx0"]),
        gal3_msa_json=gal3_msa_json,
        mask_local_idx0=(),
    )
    return {
        "name": f"{cand_id}_apo_monomer",
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }


def _compute_v2_pocket_rmsds(
    struct_path: Path,
    *,
    chain_id: str,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
) -> dict[str, Any]:
    """Compute `motif_ca_rmsd` (`144–187`) and `pocket_heavy_rmsd` (all 10 WT pocket residues) vs `1KJL`."""
    motif = extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=False)
    cx = structure.load_structure(struct_path, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains[chain_id]
    seq = "".join(AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    meta = verify_v2_wt_motif_in_seq(seq, label=Path(struct_path).stem)
    s36_idx0 = int(meta["s36_start_idx0"])

    ca_pred = np.asarray([ch._atom_coord(s36_idx0 + k, "CA") for k in range(GAL3_V2_LEN)], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(ca_pred, motif["ca_xyz"])
    motif_ca_rmsd = float(np.sqrt(np.mean(np.sum(((ca_pred - mc) @ rot + tc - motif["ca_xyz"]) ** 2, axis=-1))))

    ref_by_kjl: dict[int, dict[str, np.ndarray]] = {}
    for rnum, _c, atoms in motif["residues"]:
        ref_by_kjl[int(rnum)] = {an: np.asarray(xyz, dtype=np.float64) for _el, an, xyz in atoms}

    sq_dists: list[float] = []
    for kjl_resid in GAL3_V2_WT_POCKET_1KJL_RESIDS:
        ri = s36_idx0 + (kjl_resid - GAL3_V2_RANGE[0])
        pred_atoms = {
            str(ch.atom_names[ai]).strip(): (np.asarray(ch.xyz[ai], dtype=np.float64) - mc) @ rot + tc
            for ai in np.nonzero(ch.atom_res == ri)[0]
            if str(ch.elements[ai]).strip().upper() != "H"
        }
        for an, ref_xyz in ref_by_kjl[kjl_resid].items():
            if an in pred_atoms:
                sq_dists.append(float(np.sum((pred_atoms[an] - ref_xyz) ** 2)))
    pocket_heavy_rmsd = float(np.sqrt(np.mean(sq_dists))) if sq_dists else 99.9
    return {
        "s36_start_idx0": s36_idx0,
        "motif_ca_rmsd_A": round(motif_ca_rmsd, 4),
        "pocket_heavy_rmsd_A": round(pocket_heavy_rmsd, 4),
        "n_pocket_heavy_atoms": len(sq_dists),
    }


def evaluate_v2_stage1_monomer(
    *,
    cand_id: str,
    apo_cif: Path,
    apo_summary_json: Path | Mapping[str, Any],
    apo_confidences_json: Path | Mapping[str, Any] | None = None,
    chain_id: str = "A",
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    packing_gates: Mapping[str, float] = STAGE1_PACKING_GATES,
    apo_gates: Mapping[str, float] = STAGE1_APO_GATES,
) -> dict[str, Any]:
    """Evaluate Stage 1 packing + Apo Monomer AF3 confidence + WT pocket pre-organization."""
    packing = evaluate_v2_stage1_packing(
        apo_cif, chain_id=chain_id, pdb_1kjl=pdb_1kjl, gates=packing_gates
    )
    rmsd = _compute_v2_pocket_rmsds(apo_cif, chain_id=chain_id, pdb_1kjl=pdb_1kjl)
    cx = structure.load_structure(apo_cif, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains[chain_id]
    s36_idx0 = int(rmsd["s36_start_idx0"])
    frozen_idx = list(range(s36_idx0, s36_idx0 + GAL3_V2_LEN))
    designed_idx = [i for i in range(ch.n_res) if i not in set(frozen_idx)]

    summ = (
        json.loads(Path(apo_summary_json).read_text(encoding="utf-8"))
        if isinstance(apo_summary_json, (str, Path))
        else dict(apo_summary_json)
    )
    conf = (
        json.loads(Path(apo_confidences_json).read_text(encoding="utf-8"))
        if isinstance(apo_confidences_json, (str, Path))
        else (dict(apo_confidences_json) if apo_confidences_json is not None else None)
    )
    apo_ptm = float(summ.get("ptm") or 0.0)
    apo_plddt = float(summ.get("mean_plddt") or 0.0)
    if conf and conf.get("atom_plddts"):
        apo_plddt = float(np.mean(conf["atom_plddts"]))
    if 0.0 < apo_plddt <= 1.0:
        apo_plddt *= 100.0
    designed_plddt = w16._extract_designed_ca_plddts(cx, chain_id, designed_idx, conf, apo_plddt)

    pae_des_to_motif = 0.0
    if conf and conf.get("pae") is not None:
        pae_mat = np.asarray(conf["pae"], dtype=np.float64)
        if conf.get("token_chain_ids"):
            toks = [k for k, c in enumerate(conf["token_chain_ids"]) if str(c) == chain_id]
        else:
            toks = list(range(min(ch.n_res, pae_mat.shape[0])))
        d_tok = [toks[i] for i in designed_idx if i < len(toks)]
        f_tok = [toks[i] for i in frozen_idx if i < len(toks)]
        if d_tok and f_tok:
            pae_des_to_motif = 0.5 * (
                float(np.mean(pae_mat[np.ix_(d_tok, f_tok)]))
                + float(np.mean(pae_mat[np.ix_(f_tok, d_tok)]))
            )

    af3_reasons: list[str] = []
    if apo_plddt < float(apo_gates["apo_plddt_min"]):
        af3_reasons.append(f"apo_pLDDT={apo_plddt:.2f}<{apo_gates['apo_plddt_min']}")
    if designed_plddt < float(apo_gates["designed_plddt_min"]):
        af3_reasons.append(f"designed_pLDDT={designed_plddt:.2f}<{apo_gates['designed_plddt_min']}")
    if apo_ptm < float(apo_gates["apo_ptm_min"]):
        af3_reasons.append(f"apo_pTM={apo_ptm:.3f}<{apo_gates['apo_ptm_min']}")
    if rmsd["motif_ca_rmsd_A"] > float(apo_gates["motif_ca_rmsd_max_A"]):
        af3_reasons.append(f"motif_ca_rmsd={rmsd['motif_ca_rmsd_A']:.3f}>{apo_gates['motif_ca_rmsd_max_A']}")
    if rmsd["pocket_heavy_rmsd_A"] > float(apo_gates["pocket_heavy_rmsd_max_A"]):
        af3_reasons.append(f"pocket_heavy_rmsd={rmsd['pocket_heavy_rmsd_A']:.3f}>{apo_gates['pocket_heavy_rmsd_max_A']}")
    if pae_des_to_motif > float(apo_gates["pae_designed_to_motif_max_A"]):
        af3_reasons.append(
            f"pae_designed_to_motif={pae_des_to_motif:.2f}>{apo_gates['pae_designed_to_motif_max_A']}"
        )

    all_reasons = list(packing["reject_reasons"]) + af3_reasons
    stage1_pass = bool(packing["packing_pass"] and len(af3_reasons) == 0)
    return {
        "cand_id": cand_id,
        **packing,
        **rmsd,
        "apo_pLDDT": round(apo_plddt, 2),
        "designed_pLDDT": round(designed_plddt, 2),
        "apo_pTM": round(apo_ptm, 4),
        "pae_designed_to_motif_A": round(pae_des_to_motif, 3),
        "af3_pass": len(af3_reasons) == 0,
        "stage1_pass": stage1_pass,
        "reject_reasons": all_reasons,
    }


# ---------------------------------------------------------------------------
# Stage 2: Coiled-Coil C3 Attachment, 200-Step MCMC Optimizer & Apo 3x Trimer
# ---------------------------------------------------------------------------
def classify_cc_heptad_positions(cc_len: int, *, heptad_phase: int) -> dict[str, list[int]]:
    """Return 0-based coiled-coil indices grouped by heptad register (`a, b, c, d, e, f, g`)."""
    letters = "abcdefg"
    groups: dict[str, list[int]] = {ch: [] for ch in letters}
    for i in range(int(cc_len)):
        if i < int(heptad_phase):
            continue
        reg = letters[(i - int(heptad_phase)) % 7]
        groups[reg].append(i)
    return groups


def evaluate_cc_objective(
    cc_seq: str,
    *,
    heptad_phase: int,
    monomer_plus_adapter: str = "",
    mpnn_ll_fn: Callable[[str], float] | None = None,
    ddg_fn: Callable[[str], float] | None = None,
) -> dict[str, Any]:
    """Compute composite MCMC objective `J_cc = 1.0*LL_MPNN - 0.15*dG_inter + 0.50*N_eg - 0.50*P_dimer`."""
    seq = str(cc_seq).strip().upper()
    groups = classify_cc_heptad_positions(len(seq), heptad_phase=heptad_phase)
    a_pos = groups["a"]
    d_pos = groups["d"]
    e_pos = groups["e"]
    g_pos = groups["g"]

    # 1. ProteinMPNN log-likelihood (callback or trimer-heptad log-likelihood proxy)
    if mpnn_ll_fn is not None:
        ll_mpnn = float(mpnn_ll_fn(seq))
    else:
        ll_vals: list[float] = []
        for i in a_pos:
            ll_vals.append(_MPNN_PRIOR_A.get(seq[i], -3.0))
        for i in d_pos:
            ll_vals.append(_MPNN_PRIOR_D.get(seq[i], -3.0))
        for i in e_pos + g_pos:
            ll_vals.append(_MPNN_PRIOR_EG.get(seq[i], -2.0))
        ll_mpnn = float(np.mean(ll_vals)) if ll_vals else 0.0

    # 2. Inter-helical g_i <-> e'_{i+1} salt bridges (i_e == i_g + 5 in parallel C3 coiled-coil)
    n_eg_saltbridges = 0
    n_eg_repulsions = 0
    for gi in g_pos:
        ei = gi + 5
        if ei < len(seq):
            pair = (seq[gi], seq[ei])
            if pair in _OPPOSITE_CHARGE:
                n_eg_saltbridges += 1
            elif pair in _SAME_CHARGE:
                n_eg_repulsions += 1

    # 3. Dimer-bias penalty: Harbury dimer switches (I@a + L@d and L@a + V@d favor C2 over C3)
    p_dimer_bias = 0.0
    for ai in a_pos:
        di = ai + 3
        aa_a = seq[ai]
        aa_d = seq[di] if di < len(seq) else ""
        if (aa_a == "I" and aa_d == "L") or (aa_a == "L" and aa_d == "V"):
            p_dimer_bias += 1.5
        elif aa_a == "L" and aa_d == "L":
            p_dimer_bias += 0.6
        elif aa_d == "V":
            p_dimer_bias += 0.8
        elif aa_a != "I":
            p_dimer_bias += 0.3

    # 4. Inter-chain coiled-coil dG_inter (Rosetta callback or hydrophobic core + salt-bridge physics proxy)
    if ddg_fn is not None:
        dg_cc_inter = float(ddg_fn(seq))
    else:
        # Each I@a / I,L@d buried in C3 trimer contributes ~ -2.8 to -3.6 kcal/mol across 3 interfaces
        hyd_e = {"I": -3.5, "L": -3.1, "V": -2.2}
        e_core = sum(hyd_e.get(seq[i], 1.5) for i in a_pos + d_pos)
        e_elec = -1.8 * float(n_eg_saltbridges) + 2.0 * float(n_eg_repulsions)
        dg_cc_inter = max(-60.0, e_core + e_elec)

    j_cc = (
        1.0 * ll_mpnn
        - 0.15 * dg_cc_inter
        + 0.50 * float(n_eg_saltbridges)
        - 0.50 * float(p_dimer_bias)
    )
    full_test_seq = (str(monomer_plus_adapter).strip().upper() + seq) if monomer_plus_adapter else seq
    return {
        "cc_seq": seq,
        "full_len": len(full_test_seq),
        "J_cc": round(float(j_cc), 6),
        "ll_mpnn": round(float(ll_mpnn), 6),
        "dg_cc_inter": round(float(dg_cc_inter), 6),
        "n_eg_saltbridges": int(n_eg_saltbridges),
        "n_eg_repulsions": int(n_eg_repulsions),
        "p_dimer_bias": round(float(p_dimer_bias), 4),
    }


def optimize_coiled_coil_mcmc(
    stalk_name: str,
    *,
    initial_cc_seq: str | None = None,
    heptad_phase: int | None = None,
    monomer_plus_adapter: str = "",
    n_steps: int = 200,
    t_init: float = 0.25,
    t_final: float = 0.03,
    seed: int = 20261201,
    top_k: int = 3,
    mpnn_ll_fn: Callable[[str], float] | None = None,
    ddg_fn: Callable[[str], float] | None = None,
) -> dict[str, Any]:
    """200-step deterministic MCMC over coiled-coil `a/d/e/g` positions keeping monomer core frozen."""
    if stalk_name not in COILED_COIL_TEMPLATES and initial_cc_seq is None:
        raise ValueError(f"Unknown stalk_name={stalk_name!r}; expected {sorted(COILED_COIL_TEMPLATES)}")
    tpl = COILED_COIL_TEMPLATES.get(stalk_name, {})
    cur_seq = str(initial_cc_seq or tpl["sequence"]).strip().upper()
    phase = int(tpl["heptad_phase"] if heptad_phase is None else heptad_phase)

    prefix_u = str(monomer_plus_adapter).strip().upper()
    nat_pro_1based: tuple[int, ...] = ()
    if prefix_u and GAL3_V2_WT_C173S_SEQ in prefix_u:
        s36_idx0 = prefix_u.index(GAL3_V2_WT_C173S_SEQ)
        nat_pro_1based = (s36_idx0 + GAL3_V2_NATIVE_PRO_1BASED,)

    init_hyg = check_v2_sequence_hygiene(prefix_u + cur_seq, label=f"mcmc_init_{stalk_name}", native_pro_positions_1based=nat_pro_1based)
    if not init_hyg["hygiene_ok"]:
        raise ValueError(f"Initial coiled-coil sequence failed hygiene: {init_hyg}")

    groups = classify_cc_heptad_positions(len(cur_seq), heptad_phase=phase)
    mutable_pool: list[tuple[int, str, tuple[str, ...]]] = []
    for i in groups["a"]:
        mutable_pool.append((i, "a", MCMC_ALLOWED_A))
    for i in groups["d"]:
        mutable_pool.append((i, "d", MCMC_ALLOWED_D))
    for i in groups["e"]:
        mutable_pool.append((i, "e", MCMC_ALLOWED_EG))
    for i in groups["g"]:
        mutable_pool.append((i, "g", MCMC_ALLOWED_EG))
    mutable_pool.sort(key=lambda x: x[0])
    if not mutable_pool:
        raise ValueError(f"No mutable a/d/e/g positions found in {stalk_name} (len={len(cur_seq)}, phase={phase})")

    rng = random.Random(int(seed))
    cur_eval = evaluate_cc_objective(
        cur_seq,
        heptad_phase=phase,
        monomer_plus_adapter=prefix_u,
        mpnn_ll_fn=mpnn_ll_fn,
        ddg_fn=ddg_fn,
    )
    init_eval = dict(cur_eval)
    best_eval = dict(cur_eval)
    seen_variants: dict[str, dict[str, Any]] = {cur_seq: dict(cur_eval)}

    current_trace: list[float] = [float(cur_eval["J_cc"])]
    monotone_best_trace: list[float] = [float(best_eval["J_cc"])]
    accepted_steps = 0
    rejected_hygiene = 0

    steps = max(1, int(n_steps))
    for step in range(steps):
        frac = float(step) / float(max(1, steps - 1))
        temp = float(t_init) * ((float(t_final) / float(t_init)) ** frac)

        pos_idx, _reg, allowed = rng.choice(mutable_pool)
        choices = [aa for aa in allowed if aa != cur_seq[pos_idx]]
        if not choices:
            current_trace.append(float(cur_eval["J_cc"]))
            monotone_best_trace.append(float(best_eval["J_cc"]))
            continue
        new_aa = rng.choice(choices)
        prop_seq = cur_seq[:pos_idx] + new_aa + cur_seq[pos_idx + 1 :]

        # Enforce 0 Cys / 0 Pro / 0 sequon / 0 His-tag at every proposal
        full_prop = prefix_u + prop_seq
        if "C" in prop_seq or "P" in prop_seq or "HHHH" in full_prop or SEQUON_RE.search(full_prop):
            rejected_hygiene += 1
            current_trace.append(float(cur_eval["J_cc"]))
            monotone_best_trace.append(float(best_eval["J_cc"]))
            continue

        prop_eval = evaluate_cc_objective(
            prop_seq,
            heptad_phase=phase,
            monomer_plus_adapter=prefix_u,
            mpnn_ll_fn=mpnn_ll_fn,
            ddg_fn=ddg_fn,
        )
        delta = float(prop_eval["J_cc"]) - float(cur_eval["J_cc"])
        if delta >= 0.0 or rng.random() < math.exp(max(-50.0, delta / max(1e-6, temp))):
            cur_seq = prop_seq
            cur_eval = prop_eval
            accepted_steps += 1
            seen_variants[cur_seq] = dict(cur_eval)
            if float(cur_eval["J_cc"]) > float(best_eval["J_cc"]):
                best_eval = dict(cur_eval)

        current_trace.append(float(cur_eval["J_cc"]))
        monotone_best_trace.append(float(best_eval["J_cc"]))

    ranked = sorted(seen_variants.values(), key=lambda r: (-float(r["J_cc"]), str(r["cc_seq"])))
    top_variants = ranked[: max(1, int(top_k))]
    for rank_i, var in enumerate(top_variants, start=1):
        hyg = check_v2_sequence_hygiene(
            prefix_u + str(var["cc_seq"]),
            label=f"{stalk_name}_mcmc_r{rank_i}",
            native_pro_positions_1based=nat_pro_1based,
        )
        if not hyg["hygiene_ok"]:
            raise RuntimeError(f"MCMC variant failed hygiene: {hyg}")
        var["rank"] = rank_i
        var["hygiene"] = hyg

    return {
        "stalk_name": stalk_name,
        "heptad_phase": phase,
        "n_steps": int(n_steps),
        "seed": int(seed),
        "initial_cc_seq": init_eval["cc_seq"],
        "initial_J_cc": init_eval["J_cc"],
        "best_cc_seq": best_eval["cc_seq"],
        "best_J_cc": best_eval["J_cc"],
        "best_metrics": best_eval,
        "accepted_steps": accepted_steps,
        "rejected_hygiene": rejected_hygiene,
        "current_trace": current_trace,
        "monotone_best_trace": monotone_best_trace,
        "top_variants": top_variants,
    }


def extend_coiled_coil_heptads(
    stalk_name: str,
    *,
    target_heptads: int | None = DEFAULT_CC_HEPTADS,
) -> tuple[str, int, str]:
    """Return `(cc_seq, heptad_phase, effective_stalk_name)`, defaulting to 5 heptads (supporting 5 and 6; 38–47 aa)."""
    if stalk_name not in COILED_COIL_TEMPLATES:
        raise ValueError(f"Unknown stalk_name={stalk_name!r}; expected {sorted(COILED_COIL_TEMPLATES)}")
    tpl = COILED_COIL_TEMPLATES[stalk_name]
    base_seq = str(tpl["sequence"]).strip().upper()
    phase = int(tpl["heptad_phase"])
    if target_heptads is None:
        return base_seq, phase, stalk_name

    n_hep = int(target_heptads)
    if n_hep not in SUPPORTED_CC_HEPTADS:
        raise ValueError(f"target_heptads must be in {SUPPORTED_CC_HEPTADS} (38–47 aa), got {n_hep}")
    base_full_heptads = 4
    extra_heptads = n_hep - base_full_heptads

    if stalk_name == "CC-Tri-32":
        insert_blocks = ("IAAIKQE", "IAAIKKE")
        insert_idx = phase + 3 * 7  # before final heptad + C-cap ("IAAIKQEIAA")
        stem_tag = f"CC-Tri-{n_hep}h"
    else:  # GCN4-pII-31
        insert_blocks = ("IEEILSK", "IAEIEKK")
        insert_idx = phase + 3 * 7  # before final heptad + C-cap ("IARIKKLIG")
        stem_tag = f"GCN4-pII-{n_hep}h"

    extension = "".join(insert_blocks[i % len(insert_blocks)] for i in range(extra_heptads))
    ext_seq = base_seq[:insert_idx] + extension + base_seq[insert_idx:]
    hyg = check_v2_sequence_hygiene(ext_seq, label=stem_tag)
    if not hyg["hygiene_ok"]:
        raise ValueError(f"Extended coiled-coil failed hygiene: {hyg}")
    return ext_seq, phase, stem_tag


def attach_c3_stalk_and_optimize(
    *,
    cand_id: str,
    monomer_seq: str,
    adapters: Sequence[str] = ("GSAA", "AEAAK", "GSAAEA"),
    stalks: Sequence[str] = ("CC-Tri-32", "GCN4-pII-31"),
    cc_heptads: int | None = DEFAULT_CC_HEPTADS,
    n_steps: int = 200,
    seed: int = 20261201,
    top_k: int = 3,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> list[dict[str, Any]]:
    """Attach semi-rigid adapters + C3 stalks, run deterministic 200-step MCMC, and return top variants."""
    m_seq = str(monomer_seq).strip().upper()
    verify_v2_wt_motif_in_seq(m_seq, label=cand_id)

    variants_out: list[dict[str, Any]] = []
    combo_idx = 0
    for ad_name in adapters:
        ad_seq = ADAPTER_SEQS[ad_name]
        for st_name in stalks:
            init_cc_seq, phase, eff_stalk_name = extend_coiled_coil_heptads(
                st_name, target_heptads=cc_heptads
            )
            mcmc = optimize_coiled_coil_mcmc(
                eff_stalk_name,
                initial_cc_seq=init_cc_seq,
                heptad_phase=phase,
                monomer_plus_adapter=m_seq + ad_seq,
                n_steps=n_steps,
                seed=int(seed) + combo_idx * 17,
                top_k=top_k,
            )
            combo_idx += 1
            for var in mcmc["top_variants"]:
                cc_seq = str(var["cc_seq"])
                sub_seq = m_seq + ad_seq + cc_seq
                verify_v2_wt_motif_in_seq(sub_seq, label=f"{cand_id}_{ad_name}_{eff_stalk_name}_r{var['rank']}")
                st_tag = eff_stalk_name.lower().replace("-", "")
                vid = f"{cand_id}_{ad_name.lower()}_{st_tag}_m{int(var['rank'])}"
                variants_out.append(
                    {
                        "cand_id": vid,
                        "monomer_id": cand_id,
                        "monomer_seq": m_seq,
                        "adapter_name": ad_name,
                        "adapter_seq": ad_seq,
                        "stalk_name": eff_stalk_name,
                        "base_stalk_name": st_name,
                        "cc_heptads": int(cc_heptads) if cc_heptads is not None else 4,
                        "heptad_phase": int(phase),
                        "cc_seq": cc_seq,
                        "cc_start_idx0": len(m_seq) + len(ad_seq),
                        "cc_len": len(cc_seq),
                        "subunit_seq": sub_seq,
                        "subunit_len": len(sub_seq),
                        "J_cc": var["J_cc"],
                        "n_eg_saltbridges": var["n_eg_saltbridges"],
                        "p_dimer_bias": var["p_dimer_bias"],
                        "mcmc_initial_J_cc": mcmc["initial_J_cc"],
                        "gal3_msa_json": str(gal3_msa_json),
                    }
                )
    variants_out.sort(key=lambda r: (-float(r["J_cc"]), str(r["cand_id"])))
    return variants_out


def build_v2_step_a_stalk_af3_jsons(
    *,
    cand_id: str,
    cc_seq: str,
    out_dir: Path | None = None,
    seeds: Sequence[int] = (101, 202),
    bucket: int = 256,
    native_pro_positions_1based: Sequence[int] = (),
) -> dict[str, Any]:
    """Step-A isolated `3×` vs `2×` stalk AF3 verification JSON emitter (`bucket=256`, `N_MSA=1, pairedMsa=''`)."""
    seq = str(cc_seq).strip().upper()
    hyg = check_v2_sequence_hygiene(
        seq,
        label=f"{cand_id}_step_a_stalk",
        native_pro_positions_1based=native_pro_positions_1based,
    )
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cand_id}: Step-A stalk failed hygiene: {hyg}")
    if 3 * len(seq) > int(bucket):
        raise ValueError(f"{cand_id}: 3x stalk tokens ({3 * len(seq)}) exceeds bucket={bucket}")

    def _make_oligomer_payload(n_copies: int, seed_val: int) -> dict[str, Any]:
        cids = ("A", "B", "C")[:n_copies]
        return {
            "name": f"{cand_id}_step_a_stalk_{n_copies}x_s{int(seed_val)}",
            "modelSeeds": [int(seed_val)],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": cid,
                        "sequence": seq,
                        "unpairedMsa": f">{cid}\n{seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
                for cid in cids
            ],
        }

    trimer_payloads: list[dict[str, Any]] = []
    dimer_payloads: list[dict[str, Any]] = []
    trimer_paths: list[str] = []
    dimer_paths: list[str] = []
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    for s in seeds:
        p3 = _make_oligomer_payload(3, int(s))
        p2 = _make_oligomer_payload(2, int(s))
        trimer_payloads.append(p3)
        dimer_payloads.append(p2)
        if out_dir is not None:
            j3 = Path(out_dir) / f"{cand_id}_step_a_stalk_3x_s{int(s)}.json"
            j2 = Path(out_dir) / f"{cand_id}_step_a_stalk_2x_s{int(s)}.json"
            _write_json(j3, p3, indent=0)
            _write_json(j2, p2, indent=0)
            trimer_paths.append(str(j3))
            dimer_paths.append(str(j2))

    return {
        "cand_id": cand_id,
        "step": "step_a_stalk_3x_vs_2x",
        "cc_seq": seq,
        "cc_len": len(seq),
        "bucket": int(bucket),
        "buckets": [int(bucket)],
        "n_msa": 1,
        "paired_msa": "",
        "seeds": [int(s) for s in seeds],
        "trimer_3x_jsons": trimer_paths,
        "dimer_2x_jsons": dimer_paths,
        "trimer_3x_payloads": trimer_payloads,
        "dimer_2x_payloads": dimer_payloads,
    }


def build_v2_step_c_af3h_config(
    *,
    cand_id: str,
    monomer_seq: str,
    adapter_seq: str,
    cc_seq: str,
    heptad_phase: int = 2,
    n_mutable_heptads: int = 2,
    out_path: Path | None = None,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Step-C conditional frozen-head junction+N-cap `af3_hall` config emitter.

    Locks monomer head `1..L_monomer` 100% via `mask_exclude`, and restricts `explicit_positions`
    strictly to the adapter + first 1–2 coiled-coil heptads (including N-cap).
    """
    m_seq = str(monomer_seq).strip().upper()
    ad_seq = str(adapter_seq).strip().upper()
    cc_s = str(cc_seq).strip().upper()
    sub_seq = m_seq + ad_seq + cc_s
    verify_v2_wt_motif_in_seq(m_seq, label=f"{cand_id}_step_c_monomer")
    verify_v2_wt_motif_in_seq(sub_seq, label=f"{cand_id}_step_c_subunit")

    n_hep = int(n_mutable_heptads)
    if n_hep not in (1, 2):
        raise ValueError(f"n_mutable_heptads must be 1 or 2, got {n_hep}")

    l_monomer = len(m_seq)
    l_adapter = len(ad_seq)
    if l_adapter <= 0:
        raise ValueError(f"{cand_id}: adapter_seq must be non-empty")

    locked_head_1based = list(range(1, l_monomer + 1))
    mut_start_1based = l_monomer + 1
    ncap_plus_heptads = int(heptad_phase) + 7 * n_hep
    mut_end_1based = min(len(sub_seq), l_monomer + l_adapter + ncap_plus_heptads)
    mutable_positions_1based = list(range(mut_start_1based, mut_end_1based + 1))
    if not mutable_positions_1based:
        raise ValueError(f"{cand_id}: empty mutable junction+N-cap range")

    cfg: dict[str, Any] = {
        "name": f"{cand_id}_step_c_junction_ncap",
        "job": f"{cand_id}_step_c",
        "seed": int(seed),
        "binder_seq": sub_seq,
        "binder_length": len(sub_seq),
        "oligo": "AAA+,AA-",
        "losses": "ipsae_min,iptm,plddt,ptm",
        "loss_weights": "1.5,1.0,0.5,0.5",
        "mask_mode": "explicit",
        "explicit_positions": mutable_positions_1based,
        "mask_exclude": locked_head_1based,
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "allow_init_forbidden": True,
        "mutation_method": "blosum",
        "mutation_rate": "3-1",
        "T_init": 0.06,
        "T_final": 0.02,
        "t_min": 0.02,
        "temp_schedule": "exp",
        "half_life": 25.0,
        "plateau_enabled": True,
        "min_steps": 30,
        "plateau_patience": 20,
        "max_steps": 80,
        "num_recycles": 3,
        "num_diffusion_samples": 1,
        "buckets": [256, 384, 512, 768],
    }
    unknown = set(cfg) - set(af3h_config.DEFAULTS)
    if unknown:
        raise KeyError(f"Step-C af3_hall config has unknown DEFAULTS keys: {sorted(unknown)}")

    written_path: str | None = None
    if out_path is not None:
        _write_json(Path(out_path), cfg, indent=2)
        af3h_config.load_config(out_path)
        written_path = str(out_path)

    return {
        "cand_id": cand_id,
        "step": "step_c_frozen_head_junction_ncap_af3h",
        "l_monomer": l_monomer,
        "l_adapter": l_adapter,
        "n_mutable_heptads": n_hep,
        "locked_head_range_1based": [1, l_monomer],
        "mutable_junction_range_1based": [mut_start_1based, mut_end_1based],
        "config_path": written_path,
        "config": cfg,
    }


def build_v2_stage2_homotrimer_apo_af3_json(
    *,
    cand_id: str,
    subunit_seq: str,
    chain_ids: Sequence[str] = ("A", "B", "C"),
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Build mandatory Stage 2 Apo 3× Homotrimer AF3 JSON (3 identical chains, block-diagonal WT MSA)."""
    if len(chain_ids) != 3:
        raise ValueError(f"Expected 3 chains for homotrimer, got {chain_ids}")
    seq = str(subunit_seq).strip().upper()
    meta = verify_v2_wt_motif_in_seq(seq, label=cand_id)
    unp = _build_v2_block_diagonal_msa(
        full_seq=seq,
        s36_start_idx0=int(meta["s36_start_idx0"]),
        gal3_msa_json=gal3_msa_json,
        mask_local_idx0=(),
    )
    return {
        "name": f"{cand_id}_apo_homotrimer_3x",
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": str(cid),
                    "sequence": seq,
                    "unpairedMsa": unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for cid in chain_ids
        ],
    }


def _infer_cc_heptad_phase(cc_seq: str) -> int:
    """Infer 0-based heptad `a`-register phase (`0..6`) from `I/L/V` periodicity when not supplied."""
    seq = str(cc_seq).strip().upper()
    if not seq:
        return 0
    best_p = 2
    best_score = -1e9
    for p in (2, 1, 0, 3, 4, 5, 6):
        groups = classify_cc_heptad_positions(len(seq), heptad_phase=p)
        ad_set = set(groups["a"]) | set(groups["d"])
        ad_hyd = sum(1 for i in ad_set if seq[i] in ("I", "L", "V", "M"))
        non_ad_hyd = sum(1 for i in range(len(seq)) if i not in ad_set and seq[i] in ("I", "L", "V"))
        score = float(ad_hyd) - 0.5 * float(non_ad_hyd)
        if score > best_score:
            best_score = score
            best_p = p
    return int(best_p)


def _extract_cc_ca_plddt(
    cx: structure.ComplexCoords,
    cid: str,
    cc_idx_range: Sequence[int],
    conf: Mapping[str, Any] | None,
) -> float:
    """Extract mean CA pLDDT (`0..100`) over `[cc_start:cc_end]` strictly from `confidences.json`."""
    if conf is None or not cc_idx_range:
        return 0.0
    ch = cx.all_chains.get(cid)
    if ch is None:
        return 0.0

    atom_pl = list(conf.get("atom_plddts") or [])
    total_atoms = sum(len(c.xyz) for c in cx.all_chains.values())
    vals: list[float] = []
    if atom_pl and len(atom_pl) == total_atoms:
        offset = 0
        for c_key, c_obj in cx.all_chains.items():
            if c_key == cid:
                break
            offset += len(c_obj.xyz)
        for ri in cc_idx_range:
            for ai in np.nonzero(ch.atom_res == int(ri))[0]:
                if str(ch.atom_names[ai]).strip().upper() == "CA":
                    vals.append(float(atom_pl[offset + int(ai)]))
                    break
    else:
        tok_pl = list(conf.get("token_plddts") or conf.get("ca_plddts") or [])
        tok_cids = list(conf.get("token_chain_ids") or [])
        if tok_pl and tok_cids and len(tok_pl) == len(tok_cids):
            c_toks = [k for k, tc in enumerate(tok_cids) if str(tc) == cid]
            vals = [float(tok_pl[c_toks[ri]]) for ri in cc_idx_range if ri < len(c_toks)]

    if not vals:
        return 0.0
    mean_v = float(np.mean(vals))
    if 0.0 < mean_v <= 1.0:
        mean_v *= 100.0
    return mean_v


def _fit_c3_axis_and_radii(
    chains: Sequence[structure.ChainAtoms],
    cc_start_idx0: int,
    cc_len: int,
) -> dict[str, Any]:
    """Compute C3 bundle axis (N->C and base->heads), per-residue radii, and tip-to-base splay across 3 chains."""
    end_idx = min(chains[0].n_res, int(cc_start_idx0) + int(cc_len))
    ring_centroids: list[np.ndarray] = []
    ring_ca: list[np.ndarray] = []
    for ri in range(int(cc_start_idx0), end_idx):
        pts = [ch._atom_coord(ri, "CA") for ch in chains]
        if any(p is None for p in pts):
            continue
        arr = np.asarray(pts, dtype=np.float64)
        ring_ca.append(arr)
        ring_centroids.append(arr.mean(axis=0))

    if len(ring_centroids) < 7:
        return {
            "cc_mean_radius_A": 0.0,
            "cc_min_radius_A": 0.0,
            "cc_max_radius_A": 0.0,
            "tip_splay_A": 99.9,
            "c3_axis_n_to_c": np.array([0.0, 0.0, 1.0]),
            "c3_axis_base_to_heads": np.array([0.0, 0.0, -1.0]),
        }

    cent_arr = np.asarray(ring_centroids, dtype=np.float64)
    # Average over N-terminal and C-terminal heptads to eliminate single-turn radial wobble
    n_end = min(7, max(1, len(cent_arr) // 2))
    base_to_tip = cent_arr[-n_end:].mean(axis=0) - cent_arr[:n_end].mean(axis=0)
    norm_bt = float(np.linalg.norm(base_to_tip))
    u_bt = base_to_tip / max(1e-8, norm_bt)

    # Measure axis-to-helix radius across rolling 7-residue heptads (local helix axis centroid per chain)
    ring_ca_arr = np.asarray(ring_ca, dtype=np.float64)  # (N_cc, 3, 3)
    win = min(7, len(ring_ca_arr))
    radii_per_heptad: list[float] = []
    for start_k in range(0, len(ring_ca_arr) - win + 1):
        heptad_helix_pts = ring_ca_arr[start_k : start_k + win].mean(axis=0)  # (3, 3)
        hc = heptad_helix_pts.mean(axis=0)
        vecs = heptad_helix_pts - hc[None, :]
        proj = np.outer(vecs @ u_bt, u_bt)
        perp = np.linalg.norm(vecs - proj, axis=-1)
        radii_per_heptad.append(float(np.mean(perp)))

    n_edge = max(1, min(3, len(radii_per_heptad) // 4))
    r_base = float(np.mean(radii_per_heptad[:n_edge]))
    r_tip = float(np.mean(radii_per_heptad[-n_edge:]))
    tip_splay = abs(r_tip - r_base)

    return {
        "cc_mean_radius_A": round(float(np.mean(radii_per_heptad)), 3),
        "cc_min_radius_A": round(float(np.min(radii_per_heptad)), 3),
        "cc_max_radius_A": round(float(np.max(radii_per_heptad)), 3),
        "tip_splay_A": round(float(tip_splay), 3),
        "c3_axis_n_to_c": u_bt,
        "c3_axis_base_to_heads": -u_bt,
    }


def evaluate_v2_stage2_homotrimer_apo(
    *,
    cand_id: str,
    trimer_cif: Path,
    trimer_summary_json: Path | Mapping[str, Any],
    trimer_confidences_json: Path | Mapping[str, Any] | None = None,
    cc_start_idx0: int,
    cc_len: int,
    heptad_phase: int | None = None,
    chain_ids: Sequence[str] = ("A", "B", "C"),
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gates: Mapping[str, float] = STAGE2_HOMOTRIMER_GATES,
) -> dict[str, Any]:
    """Evaluate mandatory pre-MD Stage 2 Apo 3× Homotrimer Hard Gate using stalk-scoped metrics `[cc_start:cc_end]`."""
    if len(chain_ids) != 3:
        raise ValueError(f"Expected 3 homotrimer chains, got {chain_ids}")
    cx = structure.load_structure(
        trimer_cif, target_chain=chain_ids[0], binder_chain=chain_ids[1], glycan_chain_ids=None
    )
    chains = [cx.all_chains.get(cid) for cid in chain_ids]
    if any(ch is None or ch.n_res == 0 for ch in chains):
        raise ValueError(f"{cand_id}: missing homotrimer chain(s) in {trimer_cif}")
    ch_list: list[structure.ChainAtoms] = [ch for ch in chains if ch is not None]

    summ = (
        json.loads(Path(trimer_summary_json).read_text(encoding="utf-8"))
        if isinstance(trimer_summary_json, (str, Path))
        else dict(trimer_summary_json)
    )
    conf = (
        json.loads(Path(trimer_confidences_json).read_text(encoding="utf-8"))
        if isinstance(trimer_confidences_json, (str, Path))
        else (dict(trimer_confidences_json) if trimer_confidences_json is not None else None)
    )

    # Diagnostic only: whole-chain chain_pair_iptm (NEVER gated)
    cp_iptm = summ.get("chain_pair_iptm") or []
    diag_pair_iptms: list[float] = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        if i < len(cp_iptm) and j < len(cp_iptm[i]) and cp_iptm[i][j] is not None:
            diag_pair_iptms.append(float(cp_iptm[i][j]))
    whole_chain_pair_iptm_min = min(diag_pair_iptms) if len(diag_pair_iptms) == 3 else 0.0

    cc_start = int(cc_start_idx0)
    cc_end = min(ch_list[0].n_res, cc_start + int(cc_len))
    cc_idx_range = list(range(cc_start, cc_end))

    # 1. Stalk-scoped confidence metrics from confidences.json [cc_start:cc_end]
    cc_ipsae_min = 0.0
    cc_mean_pae_max = 99.9
    cc_base_pae_max = 99.9
    if conf and conf.get("pae") is not None and len(cc_idx_range) > 0:
        pae_mat = np.asarray(conf["pae"], dtype=np.float64)
        tok_cids = list(conf.get("token_chain_ids") or [])
        chain_tok_cc: dict[str, list[int]] = {}
        if tok_cids and len(tok_cids) == pae_mat.shape[0]:
            for cid in chain_ids:
                all_c = [k for k, tc in enumerate(tok_cids) if str(tc) == cid]
                chain_tok_cc[cid] = all_c[cc_start:cc_end]
        elif pae_mat.shape[0] >= sum(ch.n_res for ch in ch_list):
            offset = 0
            for cid, ch in zip(chain_ids, ch_list):
                chain_tok_cc[cid] = list(range(offset + cc_start, offset + cc_end))
                offset += int(ch.n_res)

        if all(len(chain_tok_cc.get(cid, [])) > 0 for cid in chain_ids):
            cc_base_len = min(14, len(chain_tok_cc[chain_ids[0]]))
            pair_ipsaes: list[float] = []
            dir_mean_paes: list[float] = []
            dir_base_paes: list[float] = []
            for c1, c2 in ((chain_ids[0], chain_ids[1]), (chain_ids[1], chain_ids[2]), (chain_ids[0], chain_ids[2])):
                t1, t2 = chain_tok_cc[c1], chain_tok_cc[c2]
                ips12 = af3_scoring.compute_ipsae_directed(
                    pae_mat[np.ix_(t1, t2)], None, pae_cutoff=10.0
                )
                ips21 = af3_scoring.compute_ipsae_directed(
                    pae_mat[np.ix_(t2, t1)], None, pae_cutoff=10.0
                )
                pair_ipsaes.append(min(ips12, ips21))
                dir_mean_paes.append(float(np.mean(pae_mat[np.ix_(t1, t2)])))
                dir_mean_paes.append(float(np.mean(pae_mat[np.ix_(t2, t1)])))
                tb1, tb2 = t1[:cc_base_len], t2[:cc_base_len]
                dir_base_paes.append(float(np.mean(pae_mat[np.ix_(tb1, tb2)])))
                dir_base_paes.append(float(np.mean(pae_mat[np.ix_(tb2, tb1)])))
            cc_ipsae_min = min(pair_ipsaes)
            cc_mean_pae_max = max(dir_mean_paes)
            cc_base_pae_max = max(dir_base_paes)

    cc_plddts = [_extract_cc_ca_plddt(cx, cid, cc_idx_range, conf) for cid in chain_ids]
    cc_plddt_min = min(cc_plddts) if cc_plddts else 0.0

    # 2. Coiled-coil alpha-helical fraction >= 0.85 on all 3 chains
    cc_helix_fracs: list[float] = []
    for ch in ch_list:
        ss = _assign_residue_ss(ch)
        if cc_idx_range:
            h_cnt = sum(1 for ri in cc_idx_range if ss[ri] == "H")
            cc_helix_fracs.append(float(h_cnt) / float(len(cc_idx_range)))
        else:
            cc_helix_fracs.append(0.0)
    cc_helix_frac_min = min(cc_helix_fracs)

    # 3. C3 bundle axis, radial CA bounds [5.0, 7.2] A, tip splay <= 3.0 A, parallel polarity, heptad register
    geom = _fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_start, cc_len=cc_len)
    u_axis_nc = geom["c3_axis_n_to_c"]
    u_axis_heads = geom["c3_axis_base_to_heads"]

    helix_dots: list[float] = []
    for ch in ch_list:
        ca_pts = [ch._atom_coord(ri, "CA") for ri in cc_idx_range]
        valid_ca = [p for p in ca_pts if p is not None]
        if len(valid_ca) >= 4:
            ca_arr = np.asarray(valid_ca, dtype=np.float64)
            n_end = min(7, max(1, len(ca_arr) // 2))
            v_h = ca_arr[-n_end:].mean(axis=0) - ca_arr[:n_end].mean(axis=0)
            nv = float(np.linalg.norm(v_h))
            u_h = v_h / max(1e-8, nv) if nv > 1e-6 else np.zeros(3, dtype=np.float64)
            helix_dots.append(float(np.dot(u_h, u_axis_nc)))
        else:
            helix_dots.append(0.0)
    cc_parallel_dot_min = min(helix_dots) if len(helix_dots) == 3 else 0.0

    # Heptad register alignment: max_i |z_i - z_mean| <= 3.5 A at matched `a` CAs
    cc_seq_a = "".join(AA3_TO_1.get(str(ch_list[0].resnames[ri]).strip().upper(), "A") for ri in cc_idx_range)
    eff_phase = int(heptad_phase) if heptad_phase is not None else _infer_cc_heptad_phase(cc_seq_a)
    a_offsets = classify_cc_heptad_positions(len(cc_idx_range), heptad_phase=eff_phase)["a"]
    reg_devs: list[float] = []
    for a_off in a_offsets:
        ri = cc_start + int(a_off)
        pts_a = [ch._atom_coord(ri, "CA") for ch in ch_list]
        if any(p is None for p in pts_a):
            continue
        zs = [float(np.dot(np.asarray(p, dtype=np.float64), u_axis_nc)) for p in pts_a]
        z_mean = sum(zs) / 3.0
        reg_devs.append(max(abs(z - z_mean) for z in zs))
    cc_register_shift_max = max(reg_devs) if reg_devs else 99.9

    # 4. Head integrity (motif_ca_rmsd <= 1.0 A), inter-head clashes < 2.2 A, W181 CA triangle & orientation
    motif_rmsds: list[float] = []
    pocket_pts: list[np.ndarray] = []
    pocket_dots: list[float] = []
    head_hv_xyz: list[np.ndarray] = []
    for ch, cid in zip(ch_list, chain_ids):
        r_info = _compute_v2_pocket_rmsds(trimer_cif, chain_id=cid, pdb_1kjl=pdb_1kjl)
        motif_rmsds.append(float(r_info["motif_ca_rmsd_A"]))
        s36_i = int(r_info["s36_start_idx0"])
        w181_ri = s36_i + (181 - GAL3_V2_RANGE[0])
        w181_ca = ch._atom_coord(w181_ri, "CA")
        s36_ca = np.asarray([ch._atom_coord(s36_i + k, "CA") for k in range(GAL3_V2_LEN)], dtype=np.float64)
        _, n_fface = _resolve_exit_reference(ch, cx, s36_i, pdb_1kjl=pdb_1kjl)
        n_pocket = -n_fface
        pocket_dots.append(float(np.dot(n_pocket, u_axis_heads)))
        pocket_pts.append(np.asarray(w181_ca if w181_ca is not None else s36_ca.mean(axis=0), dtype=np.float64))
        head_mask = ch.atom_res < cc_start
        head_hv_xyz.append(ch.xyz[head_mask])

    inter_head_clashes = 0
    for i, j in ((0, 1), (1, 2), (0, 2)):
        if len(head_hv_xyz[i]) > 0 and len(head_hv_xyz[j]) > 0:
            dmat = np.linalg.norm(head_hv_xyz[i][:, None, :] - head_hv_xyz[j][None, :, :], axis=-1)
            inter_head_clashes += int(np.sum(dmat < 2.2))

    pair_dists = [
        float(np.linalg.norm(pocket_pts[i] - pocket_pts[j]))
        for i, j in ((0, 1), (1, 2), (0, 2))
    ]
    motif_ca_rmsd_max = max(motif_rmsds)
    min_pocket_axis_dot = min(pocket_dots)
    min_pocket_dist = min(pair_dists)
    max_pocket_dist = max(pair_dists)
    w181_triangle_asym = max_pocket_dist - min_pocket_dist

    reject_reasons: list[str] = []
    if cc_ipsae_min < float(gates["cc_ipsae_min"]):
        reject_reasons.append(f"cc_ipsae_min={cc_ipsae_min:.3f}<{gates['cc_ipsae_min']}")
    if cc_mean_pae_max > float(gates["cc_mean_pae_max_A"]):
        reject_reasons.append(f"cc_mean_pae_max={cc_mean_pae_max:.2f}>{gates['cc_mean_pae_max_A']}")
    if cc_base_pae_max > float(gates["cc_base_pae_max_A"]):
        reject_reasons.append(f"cc_base_pae_max={cc_base_pae_max:.2f}>{gates['cc_base_pae_max_A']}")
    if cc_plddt_min < float(gates["cc_plddt_min"]):
        reject_reasons.append(f"cc_plddt_min={cc_plddt_min:.2f}<{gates['cc_plddt_min']}")
    if cc_parallel_dot_min < float(gates["cc_parallel_dot_min"]):
        reject_reasons.append(f"cc_parallel_dot_min={cc_parallel_dot_min:.3f}<{gates['cc_parallel_dot_min']}")
    if cc_register_shift_max > float(gates["cc_register_shift_max_A"]):
        reject_reasons.append(f"cc_register_shift_max={cc_register_shift_max:.2f}>{gates['cc_register_shift_max_A']}")
    if cc_helix_frac_min < float(gates["cc_helix_frac_min"]):
        reject_reasons.append(f"cc_helix_frac_min={cc_helix_frac_min:.3f}<{gates['cc_helix_frac_min']}")
    if not (float(gates["cc_radius_min_A"]) <= geom["cc_min_radius_A"] and geom["cc_max_radius_A"] <= float(gates["cc_radius_max_A"])):
        reject_reasons.append(
            f"cc_radius=[{geom['cc_min_radius_A']},{geom['cc_max_radius_A']}] outside [{gates['cc_radius_min_A']},{gates['cc_radius_max_A']}]"
        )
    if geom["tip_splay_A"] > float(gates["tip_splay_max_A"]):
        reject_reasons.append(f"tip_splay_A={geom['tip_splay_A']}>{gates['tip_splay_max_A']}")
    if motif_ca_rmsd_max > float(gates["motif_ca_rmsd_max_A"]):
        reject_reasons.append(f"motif_ca_rmsd_max={motif_ca_rmsd_max}>{gates['motif_ca_rmsd_max_A']}")
    if inter_head_clashes > int(gates["inter_head_clash_22A_max"]):
        reject_reasons.append(f"inter_head_clashes_22A={inter_head_clashes}>{int(gates['inter_head_clash_22A_max'])}")
    if min_pocket_axis_dot < float(gates["pocket_axis_dot_min"]):
        reject_reasons.append(f"min_pocket_axis_dot={min_pocket_axis_dot:.3f}<{gates['pocket_axis_dot_min']}")
    if min_pocket_dist < float(gates["pocket_pair_dist_min_A"]) or max_pocket_dist > float(gates["pocket_pair_dist_max_A"]):
        reject_reasons.append(
            f"pocket_pair_dists=[{min_pocket_dist:.1f},{max_pocket_dist:.1f}] outside [{gates['pocket_pair_dist_min_A']},{gates['pocket_pair_dist_max_A']}]"
        )
    if w181_triangle_asym > float(gates["w181_triangle_asym_max_A"]):
        reject_reasons.append(f"w181_triangle_asym={w181_triangle_asym:.2f}>{gates['w181_triangle_asym_max_A']}")

    return {
        "cand_id": cand_id,
        "cc_ipsae_min": round(cc_ipsae_min, 4),
        "cc_mean_pae_max_A": round(cc_mean_pae_max, 3),
        "cc_base_pae_max_A": round(cc_base_pae_max, 3),
        "cc_plddt_min": round(cc_plddt_min, 2),
        "cc_parallel_dot_min": round(cc_parallel_dot_min, 4),
        "cc_register_shift_max_A": round(cc_register_shift_max, 3),
        "cc_pair_iptm_min": round(whole_chain_pair_iptm_min, 4),
        "cc_helix_frac_min": round(cc_helix_frac_min, 4),
        "cc_mean_radius_A": geom["cc_mean_radius_A"],
        "cc_min_radius_A": geom["cc_min_radius_A"],
        "cc_max_radius_A": geom["cc_max_radius_A"],
        "tip_splay_A": geom["tip_splay_A"],
        "motif_ca_rmsd_max_A": round(motif_ca_rmsd_max, 4),
        "inter_head_clashes_22A": inter_head_clashes,
        "min_pocket_axis_dot": round(min_pocket_axis_dot, 4),
        "pocket_pair_dists_A": [round(d, 2) for d in pair_dists],
        "w181_triangle_asym_A": round(w181_triangle_asym, 3),
        "heptad_phase_used": eff_phase,
        "stage2_pass": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
    }


# ---------------------------------------------------------------------------
# Stage 3: Holo N624 Glycoform-Only AF3 JSON Builder & Colab Shard Specs
# ---------------------------------------------------------------------------
def build_v2_7a_negative_control_construct(
    *,
    template_subunit_seq: str,
    cand_id: str = "v2_7a_ablated_ctl",
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
) -> dict[str, Any]:
    """Build `7A`-ablated `-ctl` (`H158A/N160A/R162A/N174A/W181A/E184A/R186A` on all 3 chains, MSA masked)."""
    seq = str(template_subunit_seq).strip().upper()
    meta = verify_v2_wt_motif_in_seq(seq, label=f"{cand_id}_template")
    s36_idx0 = int(meta["s36_start_idx0"])
    chars = list(seq)
    mask_local: list[int] = []
    for kjl_resid, mut_aa in sorted(GAL3_V2_7A_CTL_MUTS_1KJL.items()):
        local_i = kjl_resid - GAL3_V2_RANGE[0]
        chars[s36_idx0 + local_i] = mut_aa
        mask_local.append(local_i)
    ctl_seq = "".join(chars)
    nat_pro = (s36_idx0 + GAL3_V2_NATIVE_PRO_1BASED,)
    hyg = check_v2_sequence_hygiene(ctl_seq, label=cand_id, native_pro_positions_1based=nat_pro)
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cand_id}: 7A-ctl failed hygiene: {hyg}")
    unp = _build_v2_block_diagonal_msa(
        full_seq=ctl_seq,
        s36_start_idx0=s36_idx0,
        gal3_msa_json=gal3_msa_json,
        mask_local_idx0=mask_local,
    )
    return {
        "cand_id": cand_id,
        "subunit_seq": ctl_seq,
        "is_control": True,
        "control_role": "neg_ctl",
        "binder_chains": [
            {"chain_id": c, "sequence": ctl_seq, "unpairedMsa": unp, "pairedMsa": "", "templates": []}
            for c in ("B", "C", "D")
        ],
    }


def build_v2_stage3_holo_n624_bundle(
    constructs: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    target_info: Mapping[str, Any] | None = None,
    full_bare_cif: Path | None = None,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    states: Sequence[tuple[str, str, Sequence[int]]] = STAGE3_GLYCOFORM_STATES,
    include_7a_ctl: bool = True,
    priority: str = "high",
    gpu_waterfall: Sequence[str] = COLAB_WATERFALL_REQUEST,
    build_spec_fn: Callable[..., dict[str, Any]] = cpm.build_job_spec,
) -> dict[str, Any]:
    """Build Stage 3 Holo `N624` glycoform-only AF3 JSONs + Colab `pool_queue` shard JSONs (`A100 -> L4`).

    Strictly ZERO `N523`, ZERO His-tag, ZERO `H100`/`T4`/`V5E1`, and NEVER touches `pool_queue/pending/`.
    """
    out_dir = Path(out_dir)
    inputs_all = out_dir / "stage3_inputs_all"
    shards_root = out_dir / "stage3_colab_shards"
    queue_specs_dir = out_dir / "stage3_colab_queue_specs"
    inputs_all.mkdir(parents=True, exist_ok=True)
    shards_root.mkdir(parents=True, exist_ok=True)
    queue_specs_dir.mkdir(parents=True, exist_ok=True)

    n624_info = dict(target_info) if target_info is not None else w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    t_seq = str(n624_info["target_seq"])
    if "n523" in str(n624_info.get("target_id", "")).lower() or len(t_seq) != 178:
        raise ValueError(f"Expected cut-scar-clean 178-aa N624 target, got len={len(t_seq)}")

    requested_wf = [str(g).strip().upper() for g in gpu_waterfall if str(g).strip()]
    for banned in ("H100", "T4", "V5E1"):
        if banned in requested_wf:
            raise ValueError(f"Forbidden GPU tier {banned!r} in gpu_waterfall={requested_wf}")

    all_entries: list[dict[str, Any]] = []
    for c in constructs:
        cid = str(c["cand_id"])
        sub_seq = str(c["subunit_seq"]).strip().upper()
        is_ctrl = bool(c.get("is_control", False))
        ctrl_role = str(c.get("control_role", ""))
        if not is_ctrl:
            meta = verify_v2_wt_motif_in_seq(sub_seq, label=cid)
            unp = _build_v2_block_diagonal_msa(
                full_seq=sub_seq,
                s36_start_idx0=int(meta["s36_start_idx0"]),
                gal3_msa_json=Path(c.get("gal3_msa_json", gal3_msa_json)),
                mask_local_idx0=(),
            )
            b_chains = [
                {"chain_id": ch, "sequence": sub_seq, "unpairedMsa": unp, "pairedMsa": "", "templates": []}
                for ch in ("B", "C", "D")
            ]
        else:
            b_chains = list(c["binder_chains"])
        all_entries.append(
            {
                "cand_id": cid,
                "subunit_seq": sub_seq,
                "is_control": is_ctrl,
                "control_role": ctrl_role,
                "binder_chains": b_chains,
            }
        )

    if include_7a_ctl and all_entries:
        first_design = next((e for e in all_entries if not e["is_control"]), all_entries[0])
        all_entries.append(
            build_v2_7a_negative_control_construct(
                template_subunit_seq=first_design["subunit_seq"],
                cand_id=f"{first_design['cand_id']}_7a_ctl",
                gal3_msa_json=gal3_msa_json,
            )
        )

    shards_meta: list[dict[str, Any]] = []
    all_json_paths: list[str] = []
    for entry in all_entries:
        cid = str(entry["cand_id"])
        if "n523" in cid.lower():
            raise ValueError(f"N523 forbidden in Stage 3 construct id: {cid}")
        for bc in entry["binder_chains"]:
            bseq = str(bc["sequence"])
            if "HHHH" in bseq or "C" in bseq:
                raise ValueError(f"{cid}: forbidden His-tag or Cys in Stage 3 sequence")

        shard_id = f"mg3v2_{cid}"
        shard_in = shards_root / shard_id
        shard_in.mkdir(parents=True, exist_ok=True)
        for old_j in shard_in.glob("*.json"):
            old_j.unlink()

        eff_states = (
            (("pos_n624_a3g3f", "A3G3F", STAGE3_DECOY_SEEDS),)
            if entry["control_role"] == "neg_ctl"
            else states
        )
        shard_jsons: list[str] = []
        for st_name, gf_key, seeds in eff_states:
            if "n523" in st_name.lower() or "ctld" in st_name.lower():
                raise ValueError(f"N523 state forbidden in Mini-Gal3 v2: {st_name}")
            for s in seeds:
                jname = f"{cid}_{st_name}_s{int(s)}"
                payload = cs5.build_counterscreen_state_af3_json(
                    name=jname,
                    target_info=n624_info,
                    binder_chains=entry["binder_chains"],
                    glycoform_key=gf_key,
                    n_ca2_ions=0,
                    seed=int(s),
                )
                txt = json.dumps(payload, separators=(",", ":")) + "\n"
                jp_all = inputs_all / f"{jname}.json"
                jp_shard = shard_in / f"{jname}.json"
                jp_all.write_text(txt, encoding="utf-8")
                shutil.copy2(jp_all, jp_shard)
                all_json_paths.append(str(jp_all))
                shard_jsons.append(str(jp_shard))

        spec = build_spec_fn(
            job_id=shard_id,
            job_type="af3_validate",
            priority=priority,
            gpu_waterfall=requested_wf,
            input_dir=shard_in,
            output_dir=out_dir / "stage3_af3_out" / shard_id,
        )
        resolved_wf = list(spec.get("gpu_waterfall", []))
        if not resolved_wf or any(t in ("H100", "T4", "V5E1") for t in resolved_wf):
            raise ValueError(f"{shard_id}: invalid resolved gpu_waterfall={resolved_wf}")
        spec_path = _write_json(queue_specs_dir / f"{shard_id}.json", spec)
        shards_meta.append(
            {
                "shard_id": shard_id,
                "cand_id": cid,
                "is_control": entry["is_control"],
                "control_role": entry["control_role"],
                "input_dir": str(shard_in),
                "output_dir": str(out_dir / "stage3_af3_out" / shard_id),
                "queue_spec_json": str(spec_path),
                "gpu_waterfall": resolved_wf,
                "n_jsons": len(shard_jsons),
                "json_files": [Path(p).name for p in shard_jsons],
            }
        )

    manifest = {
        "pipeline": "mini_gal3_v2",
        "stage": "stage3_holo_n624",
        "generated_utc": _utc_now(),
        "n_constructs": len(all_entries),
        "n_total_jsons": len(all_json_paths),
        "n_n523_jobs": 0,
        "n_his_tag_constructs": 0,
        "touched_live_pending_queue": False,
        "shards": shards_meta,
    }
    manifest_path = _write_json(out_dir / "v2_stage3_manifest.json", manifest)
    return {**manifest, "manifest_json": str(manifest_path)}


# ---------------------------------------------------------------------------
# Smoke Structure Builders (Used ONLY in --dry-run Smoke Verification)
# ---------------------------------------------------------------------------
def _ideal_helix_ca_n_c_cb(
    n_res: int,
    *,
    start: np.ndarray,
    axis: np.ndarray,
    radial_ref: np.ndarray,
    seq: str,
) -> list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]:
    """Build ideal alpha-helix backbone + CB/CG heavy atoms along `axis` (`phi=-63, psi=-42`)."""
    u_z = np.asarray(axis, dtype=np.float64)
    u_z /= max(1e-8, float(np.linalg.norm(u_z)))
    u_x = np.asarray(radial_ref, dtype=np.float64) - np.dot(radial_ref, u_z) * u_z
    if float(np.linalg.norm(u_x)) < 1e-6:
        u_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_x -= np.dot(u_x, u_z) * u_z
    u_x /= max(1e-8, float(np.linalg.norm(u_x)))
    u_y = np.cross(u_z, u_x)

    # Ideal helix: 1.50 A rise/res, 100 deg/res, CA radius 2.3 A, N/C offset for phi=-63, psi=-42
    rise = 1.50
    twist = math.radians(100.0)
    r_ca = 2.30
    res_list: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for k in range(int(n_res)):
        th = k * twist
        rad_dir = math.cos(th) * u_x + math.sin(th) * u_y
        tan_dir = -math.sin(th) * u_x + math.cos(th) * u_y
        ca = start + (k * rise) * u_z + r_ca * rad_dir
        n_pt = ca - 0.85 * u_z - 1.10 * tan_dir - 0.35 * rad_dir
        c_pt = ca + 0.85 * u_z + 1.10 * tan_dir - 0.35 * rad_dir
        o_pt = c_pt + 1.15 * u_z + 0.30 * rad_dir
        aa1 = seq[k]
        comp = AA1_TO_3[aa1]
        atoms: list[tuple[str, str, np.ndarray]] = [
            ("N", "N", n_pt),
            ("C", "CA", ca),
            ("C", "C", c_pt),
            ("O", "O", o_pt),
        ]
        if aa1 != "G":
            cb = ca + 1.52 * rad_dir
            atoms.append(("C", "CB", cb))
            if aa1 in HYDROPHOBIC_PACKING_AA1:
                atoms.append(("C", "CG", cb + 1.40 * rad_dir))
                atoms.append(("C", "CD1", cb + 2.30 * rad_dir + 0.5 * u_z))
            elif aa1 in ("E", "K", "R", "Q", "D", "N"):
                atoms.append(("C", "CG", cb + 1.35 * rad_dir))
        res_list.append((k + 1, comp, atoms))
    return res_list


def _build_smoke_packed_monomer_cif(
    out_cif: Path,
    *,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
) -> dict[str, Any]:
    """Build a synthetic well-packed 3-helix + S3-S6 smoke monomer CIF for `--dry-run` verification."""
    motif = extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=True)
    m_res = motif["residues"]
    s36_ca = motif["ca_xyz"]
    s36_c = s36_ca.mean(axis=0)
    n_ff = motif["fface_outward_normal"]

    # Orthogonal axes spanning the S3-S6 sheet plane
    sheet_axis = s36_ca[-1] - s36_ca[0]
    sheet_axis -= np.dot(sheet_axis, n_ff) * n_ff
    sheet_axis /= max(1e-8, float(np.linalg.norm(sheet_axis)))
    perp_axis = np.cross(n_ff, sheet_axis)
    perp_axis /= max(1e-8, float(np.linalg.norm(perp_axis)))

    # 3 amphipathic 22-aa backing helices (66 aa total de novo, 0 Cys, 0 Pro, 0 sequon) packed onto F-face
    # Inward-facing core wheel positions (4, 7, 11, 14 -> cos(k*100 deg)>=0.76) carry {I, L};
    # helix caps & solvent-facing positions carry {E, K, Q, A} so exposed_hyd_patch_frac <= 0.12.
    h_seq = "EEKAIQKLQAKIEQLQKEKQKA"  # 22 aa; check_v2_sequence_hygiene clean
    b_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for idx, (_r, comp, atoms) in enumerate(m_res, start=1):
        b_res.append((idx, comp, atoms))

    helix_specs = [
        (s36_c + 7.2 * n_ff - 14.0 * sheet_axis - 5.0 * perp_axis, sheet_axis, -n_ff),
        (s36_c + 7.2 * n_ff + 14.0 * sheet_axis + 0.0 * perp_axis, -sheet_axis, -n_ff),
        (s36_c + 8.5 * n_ff - 14.0 * sheet_axis + 5.5 * perp_axis, sheet_axis, -n_ff),
    ]
    cur_rid = len(b_res) + 1
    for st, ax, rad in helix_specs:
        h_atoms = _ideal_helix_ca_n_c_cb(len(h_seq), start=st, axis=ax, radial_ref=rad, seq=h_seq)
        for _hr, h_comp, at_list in h_atoms:
            b_res.append((cur_rid, h_comp, at_list))
            cur_rid += 1

    # Ensure C-term exits apically away from GAL along n_ff (>= 18 A)
    last_rid, last_comp, last_at = b_res[-1]
    shift = (s36_c + 24.0 * n_ff) - dict((an, xyz) for _, an, xyz in last_at)["CA"]
    b_res[-1] = (last_rid, last_comp, [(el, an, xyz + shift) for el, an, xyz in last_at])

    w16._write_raw_wave16_cif(
        out_cif,
        protein_chains=[("B", b_res)],
        ligand_chains=[("G", "GAL", motif["gal_atoms"])],
        include_a3g3f_struct_conn=False,
    )
    seq = "".join(AA3_TO_1[comp] for _, comp, _ in b_res)
    return {"cif_path": out_cif, "sequence": seq, "chain_id": "B"}


def _build_smoke_homotrimer_cif(
    out_cif: Path,
    *,
    subunit_seq: str,
    cc_start_idx0: int,
    cc_len: int,
    tip_splay_offset_A: float = 0.0,
    flip_chain_c: bool = False,
    register_shift_c_A: float = 0.0,
    asym_w181_dx_A: float = 0.0,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
) -> Path:
    """Build a synthetic C3 symmetric coiled-coil homotrimer CIF (`R=6.0 Å`) for `--dry-run` and unit tests."""
    motif = extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=False)
    m_res = motif["residues"]
    s36_ca = motif["ca_xyz"]
    s36_c = s36_ca.mean(axis=0)
    n_ff = motif["fface_outward_normal"]

    # Rotate 1KJL motif so F-face points along +Z (toward CC stalk) and pocket faces -Z
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rot_align, _, _ = structure.kabsch_align(
        np.vstack([np.zeros(3), n_ff, np.array([1.0, 0.0, 0.0])]),
        np.vstack([np.zeros(3), z_hat, np.array([1.0, 0.0, 0.0])]),
    )
    # Place W181 pocket facing radially inward (-X) while sheet body extends outward (zero C3 clash)
    w181_rel = (s36_ca[181 - GAL3_V2_RANGE[0]] - s36_c) @ rot_align
    ang_w = math.pi - math.atan2(float(w181_rel[1]), float(w181_rel[0]))
    rz_inward = np.array(
        [
            [math.cos(ang_w), math.sin(ang_w), 0.0],
            [-math.sin(ang_w), math.cos(ang_w), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot_head = rot_align @ rz_inward

    head_proto: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    head_len = len(subunit_seq) - int(cc_len)
    # Place S3-S6 center at x=16.5 A with W181 facing -X (r~14.0 A -> pair dist ~24.2 A in [14,28])
    head_offset = np.array([16.5, 0.0, 0.0], dtype=np.float64)
    for k in range(head_len):
        if k < GAL3_V2_LEN:
            _, comp, atoms = m_res[k]
            tr_atoms = [(el, an, (xyz - s36_c) @ rot_head + head_offset) for el, an, xyz in atoms]
            head_proto.append((k + 1, comp, tr_atoms))
        else:
            # Backing + adapter residues rising from z=2 to z=16 A at r=12 A (clear of C3 mates)
            z_pos = 2.0 + (k - GAL3_V2_LEN) * (14.0 / max(1, head_len - GAL3_V2_LEN))
            ca = np.array([12.0, 0.0, z_pos], dtype=np.float64)
            comp = AA1_TO_3[subunit_seq[k]]
            atoms = [
                ("N", "N", ca + np.array([0.0, -1.2, -0.5])),
                ("C", "CA", ca),
                ("C", "C", ca + np.array([0.0, 1.2, 0.5])),
                ("O", "O", ca + np.array([0.5, 1.2, 1.4])),
            ]
            if subunit_seq[k] != "G":
                atoms.append(("C", "CB", ca + np.array([-1.4, 0.0, 0.0])))
            head_proto.append((k + 1, comp, atoms))

    # Place CC stalk at R=6.0 A rising cleanly along +Z from z=18 A (with optional radial tip splay)
    cc_seq = subunit_seq[cc_start_idx0 : cc_start_idx0 + cc_len]
    cc_atoms = _ideal_helix_ca_n_c_cb(
        len(cc_seq),
        start=np.array([6.0, 0.0, 18.0], dtype=np.float64),
        axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        radial_ref=np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        seq=cc_seq,
    )
    n_cc = max(1, len(cc_atoms) - 1)
    cc_proto: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for offset, (_hr, h_comp, at_list) in enumerate(cc_atoms):
        splay_dx = float(tip_splay_offset_A) * (float(offset) / float(n_cc))
        shifted_at = [(el, an, xyz + np.array([splay_dx, 0.0, 0.0])) for el, an, xyz in at_list]
        cc_proto.append((head_len + offset + 1, h_comp, shifted_at))

    # Build 3 C3-symmetric chains A, B, C (0, 120, 240 deg around Z)
    protein_chains: list[tuple[str, list[tuple[int, str, list[tuple[str, str, np.ndarray]]]]]] = []
    for c_idx, cid in enumerate(("A", "B", "C")):
        ang = math.radians(120.0 * c_idx)
        rz = np.array(
            [
                [math.cos(ang), math.sin(ang), 0.0],
                [-math.sin(ang), math.cos(ang), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        head_shift = np.array([float(asym_w181_dx_A) if c_idx == 2 else 0.0, 0.0, 0.0], dtype=np.float64)
        ch_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
        for rid, comp, at_list in head_proto:
            ch_res.append((rid, comp, [(el, an, (xyz + head_shift) @ rz) for el, an, xyz in at_list]))

        cc_use = list(cc_proto)
        if flip_chain_c and c_idx == 2:
            # Reverse residue N->C positions along Z to simulate anti-parallel 2-up 1-down helix
            z_mid = 18.0 + 0.75 * float(n_cc)
            for rid, comp, at_list in cc_use:
                rev_at = [(el, an, np.array([xyz[0], xyz[1], 2.0 * z_mid - xyz[2]]) @ rz) for el, an, xyz in at_list]
                ch_res.append((rid, comp, rev_at))
        else:
            dz_reg = float(register_shift_c_A) if c_idx == 2 else 0.0
            for rid, comp, at_list in cc_use:
                reg_at = [(el, an, (xyz + np.array([0.0, 0.0, dz_reg])) @ rz) for el, an, xyz in at_list]
                ch_res.append((rid, comp, reg_at))
        protein_chains.append((cid, ch_res))

    w16._write_raw_wave16_cif(out_cif, protein_chains=protein_chains, ligand_chains=(), include_a3g3f_struct_conn=False)
    return out_cif


def _build_smoke_homotrimer_confidences(
    trimer_cif: Path,
    *,
    cc_start_idx0: int,
    cc_len: int,
    cc_inter_pae: float = 1.15,
    cc_base_pae: float | None = None,
    head_inter_pae: float = 12.0,
    cc_plddt: float = 91.0,
    head_plddt: float = 92.0,
    chain_ids: Sequence[str] = ("A", "B", "C"),
) -> dict[str, Any]:
    """Build synthetic AF3 `confidences.json` matching `trimer_cif` atom/token counts for dry-run & tests."""
    cx = structure.load_structure(
        trimer_cif, target_chain=chain_ids[0], binder_chain=chain_ids[1], glycan_chain_ids=None
    )
    tok_cids: list[str] = []
    cc_tok_set: set[int] = set()
    cc_base_tok_set: set[int] = set()
    atom_plddts: list[float] = []
    cc_end = int(cc_start_idx0) + int(cc_len)
    cc_base_end = min(cc_end, int(cc_start_idx0) + 14)

    tok_idx = 0
    for cid in chain_ids:
        ch = cx.all_chains[cid]
        for ri in range(ch.n_res):
            tok_cids.append(cid)
            is_cc = int(cc_start_idx0) <= ri < cc_end
            if is_cc:
                cc_tok_set.add(tok_idx)
                if ri < cc_base_end:
                    cc_base_tok_set.add(tok_idx)
            tok_idx += 1
        for ai in range(len(ch.xyz)):
            ri = int(ch.atom_res[ai])
            is_cc = int(cc_start_idx0) <= ri < cc_end
            atom_plddts.append(float(cc_plddt if is_cc else head_plddt))

    n_tok = len(tok_cids)
    pae = np.full((n_tok, n_tok), float(head_inter_pae), dtype=np.float64)
    for i in range(n_tok):
        for j in range(n_tok):
            if tok_cids[i] == tok_cids[j]:
                pae[i, j] = 0.8
            elif i in cc_tok_set and j in cc_tok_set:
                if cc_base_pae is not None and (i in cc_base_tok_set or j in cc_base_tok_set):
                    pae[i, j] = float(cc_base_pae)
                else:
                    pae[i, j] = float(cc_inter_pae)

    return {
        "token_chain_ids": tok_cids,
        "pae": pae.tolist(),
        "atom_plddts": atom_plddts,
    }


# ---------------------------------------------------------------------------
# End-to-End Resumable Pipeline Driver (--dry-run N=8 / --pilot N=128)
# ---------------------------------------------------------------------------
SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "cand_id",
    "recipe_id",
    "is_control",
    "control_role",
    "stage0_pass",
    "panel_pass",
    "status",
    "seq_len",
    "n_backing_helices",
    "designed_ss_frac",
    "rg_norm",
    "n_buried_hyd_core",
    "hyd_core_frac",
    "sheet_to_helix_hyd_contacts",
    "mean_cb_neighbors_core",
    "exposed_hyd_patch_frac",
    "apo_pLDDT",
    "apo_pTM",
    "motif_ca_rmsd_A",
    "cc_ipsae_min",
    "cc_mean_pae_max_A",
    "cc_base_pae_max_A",
    "cc_plddt_min",
    "cc_parallel_dot_min",
    "cc_register_shift_max_A",
    "w181_triangle_asym_A",
    "cc_pair_iptm_min",
    "cc_helix_frac_min",
    "tip_splay_A",
)


def run_mini_gal3_v2_pipeline(
    *,
    out_dir: Path,
    mode: str = "dry-run",
    stage: str = "all",
    force: bool = False,
    seed: int = 20261201,
    cc_heptads: int | None = DEFAULT_CC_HEPTADS,
    pdb_1kjl: Path = DEFAULT_1KJL_PDB,
    gal3_msa_json: Path = DEFAULT_GAL3_MSA_JSON,
    author_rfd4_cifs: bool = False,
    verify_dataloader: bool = True,
    target_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic, `.done_<stage>`-resumable Mini-Gal3 v2 pipeline (`dry-run` N=8 or `pilot` N=128)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_dry = mode == "dry-run"
    n_per_recipe = 4 if is_dry else 64
    run_s0 = stage in ("all", "0")
    run_s1 = stage in ("all", "1")
    run_s2 = stage in ("all", "2")
    run_s3 = stage in ("all", "3")

    results: dict[str, Any] = {
        "pipeline": "mini_gal3_v2",
        "mode": mode,
        "out_dir": str(out_dir),
        "rfd3_banned": True,
        "n_per_recipe": n_per_recipe,
        "total_rollouts": n_per_recipe * 2,
        "cc_heptads": cc_heptads,
    }

    # --- Stage 0: RFD4-Proteina v0.0.3 Configs ---
    if run_s0 and not _stage_is_done(out_dir, "stage0", force=force):
        s0 = prepare_v2_rfd4_recipes(
            out_dir=out_dir,
            n_per_recipe=n_per_recipe,
            batch_size=(4 if is_dry else 8),
            seed=seed,
            pdb_1kjl=pdb_1kjl,
        )
        if author_rfd4_cifs:
            s0["validator_reports"] = validate_v2_rfd4_cifs(
                s0["recipes"], verify_dataloader=verify_dataloader
            )
        _mark_stage_done(out_dir, "stage0", {"n_per_recipe": n_per_recipe, "manifest": s0["manifest_json"]})
        results["stage0"] = s0
    elif (out_dir / "v2_rfd4_manifest.json").exists():
        results["stage0"] = json.loads((out_dir / "v2_rfd4_manifest.json").read_text(encoding="utf-8"))

    # --- Stage 1: Hydrophobic-Core Packing + Apo Monomer AF3 JSON Bundle ---
    s1_dir = out_dir / "stage1_monomer"
    s1_dir.mkdir(parents=True, exist_ok=True)
    if run_s1 and not _stage_is_done(out_dir, "stage1", force=force):
        smoke_monomers: list[dict[str, Any]] = []
        if is_dry:
            smoke_cif = s1_dir / "smoke_v2_cterm_3h_01.cif"
            sm = _build_smoke_packed_monomer_cif(smoke_cif, pdb_1kjl=pdb_1kjl)
            smoke_sum = {"ptm": 0.88, "mean_plddt": 90.5}
            s1_eval = evaluate_v2_stage1_monomer(
                cand_id="smoke_v2_cterm_3h_01",
                apo_cif=smoke_cif,
                apo_summary_json=smoke_sum,
                chain_id="B",
                pdb_1kjl=pdb_1kjl,
            )
            apo_j = build_v2_stage1_apo_monomer_af3_json(
                cand_id="smoke_v2_cterm_3h_01",
                sequence=sm["sequence"],
                gal3_msa_json=gal3_msa_json,
                seed=seed,
            )
            _write_json(s1_dir / "af3_apo_inputs" / "smoke_v2_cterm_3h_01_apo.json", apo_j, indent=0)
            smoke_monomers.append({"cand_id": "smoke_v2_cterm_3h_01", "recipe_id": "v2_cterm_3h", "sequence": sm["sequence"], **s1_eval})
        s1_report = {
            "mode": mode,
            "n_evaluated": len(smoke_monomers),
            "n_passed": sum(1 for m in smoke_monomers if m.get("stage1_pass")),
            "monomers": smoke_monomers,
        }
        _write_json(s1_dir / "stage1_packing_report.json", s1_report)
        _mark_stage_done(out_dir, "stage1", {"n_passed": s1_report["n_passed"]})
        results["stage1"] = s1_report
    elif (s1_dir / "stage1_packing_report.json").exists():
        results["stage1"] = json.loads((s1_dir / "stage1_packing_report.json").read_text(encoding="utf-8"))

    # --- Stage 2: C3 Coiled-Coil Attachment + Step-A/B/C + Apo 3x Homotrimer AF3 ---
    s2_dir = out_dir / "stage2_homotrimer"
    s2_dir.mkdir(parents=True, exist_ok=True)
    if run_s2 and not _stage_is_done(out_dir, "stage2", force=force):
        s1_monomers = results.get("stage1", {}).get("monomers", [])
        passing_m = [m for m in s1_monomers if m.get("stage1_pass")]
        if is_dry and not passing_m:
            raise RuntimeError("Dry-run smoke monomer unexpectedly failed Stage 1 packing gate!")
        stage2_variants: list[dict[str, Any]] = []
        step_a_bundles: list[dict[str, Any]] = []
        step_c_configs: list[dict[str, Any]] = []
        for m in passing_m:
            attached = attach_c3_stalk_and_optimize(
                cand_id=str(m["cand_id"]),
                monomer_seq=str(m["sequence"]),
                adapters=("GSAA", "AEAAK"),
                stalks=("CC-Tri-32", "GCN4-pII-31"),
                cc_heptads=cc_heptads,
                n_steps=200,
                seed=seed,
                top_k=3,
                gal3_msa_json=gal3_msa_json,
            )
            for idx_v, v in enumerate(attached[:2]):
                step_a_info = build_v2_step_a_stalk_af3_jsons(
                    cand_id=v["cand_id"],
                    cc_seq=v["cc_seq"],
                    out_dir=s2_dir / "step_a_stalk_af3_inputs",
                    seeds=(seed + idx_v, seed + idx_v + 100),
                    bucket=256,
                )
                step_a_bundles.append(
                    {
                        "cand_id": v["cand_id"],
                        "bucket": step_a_info["bucket"],
                        "trimer_3x_jsons": step_a_info["trimer_3x_jsons"],
                        "dimer_2x_jsons": step_a_info["dimer_2x_jsons"],
                    }
                )
                step_c_info = build_v2_step_c_af3h_config(
                    cand_id=v["cand_id"],
                    monomer_seq=v["monomer_seq"],
                    adapter_seq=v["adapter_seq"],
                    cc_seq=v["cc_seq"],
                    heptad_phase=int(v["heptad_phase"]),
                    n_mutable_heptads=2,
                    out_path=s2_dir / "step_c_af3h_configs" / f"{v['cand_id']}_step_c.json",
                    seed=seed + idx_v,
                )
                step_c_configs.append(
                    {
                        "cand_id": v["cand_id"],
                        "config_path": step_c_info["config_path"],
                        "locked_head_range_1based": step_c_info["locked_head_range_1based"],
                        "mutable_junction_range_1based": step_c_info["mutable_junction_range_1based"],
                    }
                )
                apo3_j = build_v2_stage2_homotrimer_apo_af3_json(
                    cand_id=v["cand_id"],
                    subunit_seq=v["subunit_seq"],
                    gal3_msa_json=gal3_msa_json,
                    seed=seed + idx_v,
                )
                _write_json(s2_dir / "af3_apo3x_inputs" / f"{v['cand_id']}_apo3x.json", apo3_j, indent=0)
                if is_dry and idx_v == 0:
                    sm3_cif = _build_smoke_homotrimer_cif(
                        s2_dir / f"{v['cand_id']}_smoke3x.cif",
                        subunit_seq=v["subunit_seq"],
                        cc_start_idx0=int(v["cc_start_idx0"]),
                        cc_len=int(v["cc_len"]),
                        pdb_1kjl=pdb_1kjl,
                    )
                    sm3_sum = {
                        "chain_pair_iptm": [[0.9, 0.78, 0.77], [0.78, 0.9, 0.79], [0.77, 0.79, 0.9]],
                        "chain_pair_pae_min": [[0.5, 2.4, 2.5], [2.4, 0.5, 2.3], [2.5, 2.3, 0.5]],
                    }
                    sm3_conf = _build_smoke_homotrimer_confidences(
                        sm3_cif,
                        cc_start_idx0=int(v["cc_start_idx0"]),
                        cc_len=int(v["cc_len"]),
                    )
                    s2_eval = evaluate_v2_stage2_homotrimer_apo(
                        cand_id=v["cand_id"],
                        trimer_cif=sm3_cif,
                        trimer_summary_json=sm3_sum,
                        trimer_confidences_json=sm3_conf,
                        cc_start_idx0=int(v["cc_start_idx0"]),
                        cc_len=int(v["cc_len"]),
                        heptad_phase=int(v["heptad_phase"]),
                        pdb_1kjl=pdb_1kjl,
                    )
                    v.update(s2_eval)
                else:
                    v["stage2_pass"] = False
                v["step_a_bucket"] = 256
                v["step_c_config_path"] = step_c_info["config_path"]
                stage2_variants.append(v)

        s2_report = {
            "mode": mode,
            "n_variants": len(stage2_variants),
            "n_passed": sum(1 for v in stage2_variants if v.get("stage2_pass")),
            "step_a_stalk_bundles": step_a_bundles,
            "step_c_af3h_configs": step_c_configs,
            "variants": stage2_variants,
        }
        _write_json(s2_dir / "stage2_homotrimer_report.json", s2_report)
        _mark_stage_done(out_dir, "stage2", {"n_variants": len(stage2_variants)})
        results["stage2"] = s2_report
    elif (s2_dir / "stage2_homotrimer_report.json").exists():
        results["stage2"] = json.loads((s2_dir / "stage2_homotrimer_report.json").read_text(encoding="utf-8"))

    # --- Stage 3: Holo N624 Glycoform-Only AF3 JSONs & Colab Shard Specs ---
    if run_s3 and not _stage_is_done(out_dir, "stage3", force=force):
        s2_vars = results.get("stage2", {}).get("variants", [])
        s2_pass = [v for v in s2_vars if v.get("stage2_pass")]
        if s2_pass:
            s3_manifest = build_v2_stage3_holo_n624_bundle(
                s2_pass,
                out_dir=out_dir,
                target_info=target_info,
                gal3_msa_json=gal3_msa_json,
                include_7a_ctl=True,
            )
        else:
            s3_manifest = {
                "pipeline": "mini_gal3_v2",
                "stage": "stage3_holo_n624",
                "n_constructs": 0,
                "n_total_jsons": 0,
                "n_n523_jobs": 0,
                "touched_live_pending_queue": False,
                "shards": [],
            }
            _write_json(out_dir / "v2_stage3_manifest.json", s3_manifest)
        _mark_stage_done(out_dir, "stage3", {"n_total_jsons": s3_manifest["n_total_jsons"]})
        results["stage3"] = s3_manifest
    elif (out_dir / "v2_stage3_manifest.json").exists():
        results["stage3"] = json.loads((out_dir / "v2_stage3_manifest.json").read_text(encoding="utf-8"))

    # Emit Argon-compatible summary TSV in --dry-run (or whenever Stage 1/2 rows exist)
    s1_rows = results.get("stage1", {}).get("monomers", [])
    s2_by_m = {v.get("monomer_id"): v for v in results.get("stage2", {}).get("variants", []) if v.get("stage2_pass")}
    tsv_rows: list[dict[str, Any]] = []
    for m in s1_rows:
        v2 = s2_by_m.get(m.get("cand_id"), {})
        ok = bool(m.get("stage1_pass", False))
        tsv_rows.append(
            {
                "cand_id": m.get("cand_id"),
                "recipe_id": m.get("recipe_id", "v2_cterm_3h"),
                "is_control": False,
                "control_role": "",
                "stage0_pass": ok,
                "panel_pass": bool(v2.get("stage2_pass", False)),
                "status": "PASS" if ok else "FAIL",
                "seq_len": m.get("seq_len"),
                "n_backing_helices": m.get("n_backing_helices"),
                "designed_ss_frac": m.get("designed_ss_frac"),
                "rg_norm": m.get("rg_norm"),
                "n_buried_hyd_core": m.get("n_buried_hyd_core"),
                "hyd_core_frac": m.get("hyd_core_frac"),
                "sheet_to_helix_hyd_contacts": m.get("sheet_to_helix_hyd_contacts"),
                "mean_cb_neighbors_core": m.get("mean_cb_neighbors_core"),
                "exposed_hyd_patch_frac": m.get("exposed_hyd_patch_frac"),
                "apo_pLDDT": m.get("apo_pLDDT"),
                "apo_pTM": m.get("apo_pTM"),
                "motif_ca_rmsd_A": m.get("motif_ca_rmsd_A"),
                "cc_ipsae_min": v2.get("cc_ipsae_min", ""),
                "cc_mean_pae_max_A": v2.get("cc_mean_pae_max_A", ""),
                "cc_base_pae_max_A": v2.get("cc_base_pae_max_A", ""),
                "cc_plddt_min": v2.get("cc_plddt_min", ""),
                "cc_parallel_dot_min": v2.get("cc_parallel_dot_min", ""),
                "cc_register_shift_max_A": v2.get("cc_register_shift_max_A", ""),
                "w181_triangle_asym_A": v2.get("w181_triangle_asym_A", ""),
                "cc_pair_iptm_min": v2.get("cc_pair_iptm_min", ""),
                "cc_helix_frac_min": v2.get("cc_helix_frac_min", ""),
                "tip_splay_A": v2.get("tip_splay_A", ""),
            }
        )
    if tsv_rows:
        # Include synthetic positive/negative assay control rows for Argon Wave 16 round sanity in dry-run
        if is_dry:
            tsv_rows.append(
                {
                    "cand_id": "ctl_pos_wt_gal3c",
                    "recipe_id": "control_pos",
                    "is_control": True,
                    "control_role": "pos_ctl",
                    "stage0_pass": True,
                    "panel_pass": True,
                    "status": "PASS",
                    "seq_len": 138,
                }
            )
            tsv_rows.append(
                {
                    "cand_id": "ctl_neg_7a_ablated",
                    "recipe_id": "control_neg",
                    "is_control": True,
                    "control_role": "neg_ctl",
                    "stage0_pass": False,
                    "panel_pass": False,
                    "status": "FAIL",
                    "seq_len": 138,
                }
            )
        tsv_path = _write_tsv(out_dir / "mini_gal3_v2_summary.tsv", tsv_rows, SUMMARY_TSV_FIELDS)
        results["summary_tsv"] = str(tsv_path)

    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mini-Gal3 v2 De Novo + C3 Coiled-Coil Pipeline (RFD4-Proteina v0.0.3).")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="N=8 smoke test across Stages 0-3 (no live queue enqueue).")
    mode_grp.add_argument("--pilot", action="store_true", help="N=128 Colab-ready pilot bundle (64 per recipe).")
    ap.add_argument("--stage", type=str, choices=("all", "0", "1", "2", "3"), default="all")
    ap.add_argument("--force", action="store_true", help="Ignore existing .done_<stage> markers.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument(
        "--cc-heptads",
        type=int,
        default=DEFAULT_CC_HEPTADS,
        choices=SUPPORTED_CC_HEPTADS,
        help="C3 coiled-coil length in heptads (5 or 6 heptads; 38–47 aa; default: 5).",
    )
    ap.add_argument("--pdb-1kjl", type=Path, default=DEFAULT_1KJL_PDB)
    ap.add_argument("--gal3-msa-json", type=Path, default=DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--author-rfd4-cifs", action="store_true", help="Run AtomWorks + check_annotated_cif.py on work CPU.")
    ap.add_argument("--skip-dataloader-check", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    mode = "pilot" if args.pilot else "dry-run"
    rep = run_mini_gal3_v2_pipeline(
        out_dir=args.out_dir,
        mode=mode,
        stage=args.stage,
        force=args.force,
        seed=int(args.seed),
        cc_heptads=args.cc_heptads,
        pdb_1kjl=args.pdb_1kjl,
        gal3_msa_json=args.gal3_msa_json,
        author_rfd4_cifs=bool(args.author_rfd4_cifs),
        verify_dataloader=not bool(args.skip_dataloader_check),
    )
    print(json.dumps(rep, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
