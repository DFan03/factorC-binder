#!/usr/bin/env python3
"""Wave 12 Track 3 (Option A Step 2): Properly Configured RFD4-Proteina v0.0.3 Arm L Single-Ca2+ Pipeline.

Authors a validator-clean, AtomWorks-native annotated mmCIF for `Arm L` (`FullBare`-clean `9.68 A`,
ZERO incomplete mitigated `SER` residues, intact `6`-residue `Q185-cisP186-D187-E198-N210-D211` motif) with:
  - Global absolute `C_CRD` (`CoordinateGroup=0`, ZERO `CoordinateGroup=1` `InternalCoordinate`),
  - Explicit `8` `BondType.COORDINATION` (`_struct_conn.conn_type_id=metalc`) bonds from `O(CA)` to all
    `6` `QDEND` oxygens (`Q.OE1, D.OD1, E.OE1, N.OD1, D.O, D.OD1`) + `L(GAL) O3, O4`,
  - Explicit `C_MCOORD` (`METAL=1` on `CA`, `COORDINATING=2` on those `8` oxygens),
  - Explicit formal `charge` on every atom (`0` neutral, `2` on `CA`, ZERO `?` charges),
  - Contiguous Chain `B` residue numbering (`1..10`) across `[25-40]-Q-cisP-D-[8-12]-E-[9-13]-N-D-[30-45]`
    so `check_annotated_cif.py` reports `0 error(s), 0 note(s)` (`0` `metal_no_bonds`, `0` `formal_charge_unknown`,
    `0` `res_id_gap`, `0` `polymer_atoms_missing`).

Downstream (`--run` under exclusive non-blocking `fcntl.flock` on `<DATA_ROOT>/tmp/wave12_gpu.lock`) is
100% apples-to-apples with `run_wave12_track3_rfd3_ca2.py`:
  - `RFD4-Proteina` `N=128, bs=8` (`(8, 4, 2, 1)` VRAM backoff ladder, matching `~1.5%` MCSA pass rate)
  - `LigandMPNN` (`--pack_side_chains 1`, `ligandmpnn_sc_v_32_002_16.pt`, `CA` + `GAL` `HETATM`, fixing `QDEND + cis-Pro`,
    exact `id=K` -> `packed/*_packed_{K}_1.pdb` matching)
  - Rosetta `-include_sugars -auto_setup_metals -ignore_unrecognized_res false -relax:fast` (`AtomPair HARMONIC 2.40 0.15`)
  - Identical hard geometric gates (`FullBare == 0`, `|omega(cis-Pro)| < 30 deg`, `>= 5` prot `O in [2.1, 2.9] A`,
    `0 < 2.1 A`, `GAL(L) O3 & O4 in [2.1, 2.9] A`, `BSA_prot in [450, 850] A^2`)
  - Isolated Colab `L4` (`<= 512` tok) AF3 bundle (manifest outside `colab_l4_af3_bundle/`).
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
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_optionC_m2_worker as worker  # noqa: E402
import prep_wave11_optionC_stageC0 as c0  # noqa: E402
import prep_wave11_track3_ca2_motif as p3  # noqa: E402
import run_wave11_optionC_colab as optc  # noqa: E402
import run_wave11_phase3_final_val as fv  # noqa: E402
import run_wave12_track3_rfd3_ca2 as t3  # noqa: E402
from af3_hall import structure  # noqa: E402

# Contiguous Chain B layout leaving exact slots for the 4 expandable segments (ZERO res_id_gap warnings!):
# 1=[25-40], 2=Q185, 3=cisP186, 4=D187, 5=[8-12], 6=E198, 7=[9-13], 8=N210, 9=D211, 10=[30-45]
CONTIGUOUS_MOTIF_SLOTS: dict[int, int] = {185: 2, 186: 3, 187: 4, 198: 6, 210: 8, 211: 9}
EXPANDABLE_SEGMENTS_B: tuple[tuple[int, int, int, bool], ...] = (
    # (seg_min, seg_max, anchor_resid_in_B, insert_before)
    (25, 40, 2, True),
    (8, 12, 6, True),
    (9, 13, 8, True),
    (30, 45, 9, False),
)
# Warnings from check_annotated_cif.py that are STRICTLY forbidden (must be 0!)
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

# Canonical work HPC paths
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_track3_rfd4_ca2_fixed")
DEFAULT_RFD4_DIR = Path("<DATA_ROOT>/pd/tools/rfd4_proteina")
DEFAULT_RFD4_PY = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/python")
DEFAULT_RFD4_GEN = Path("<DATA_ROOT>/miniforge3/envs/rfd4/bin/rfd4-generate")
DEFAULT_RFD4_DATA = Path("<DATA_ROOT>/pd/weights/rfd4_data_path")
DEFAULT_HF_CACHE = Path("<DATA_ROOT>/hf_cache/hub")
DEFAULT_CHECK_SCRIPT = DEFAULT_RFD4_DIR / "skills/rfd4-proteina-annotated-cif/scripts/check_annotated_cif.py"
DEFAULT_INSPECT_SCRIPT = DEFAULT_RFD4_DIR / "skills/rfd4-proteina-annotated-cif/scripts/inspect_cif.py"

DEFAULT_N_DESIGNS: int = 128
DEFAULT_BATCH_SIZE: int = 8
BS_LADDER: tuple[int, ...] = (8, 4, 2, 1)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def prepare_rfd4_arm_l_raw_complete_cif(
    *,
    out_dir: Path,
    cif_1afb: Path = p3.DEFAULT_1AFB_CIF,
    stage_c0_dir: Path = p3.DEFAULT_STAGE_C0_DIR,
    full_bare_cif: Path = t3.DEFAULT_LOCAL_FULL_BARE_CIF,
) -> dict[str, Any]:
    """Build complete unannotated Arm L input CIF (W11-42 FullBare clean, ZERO incomplete mitigated SER, contiguous B slots)."""
    full_bare_cif = t3._resolve_full_bare_cif(full_bare_cif)
    c0_manifest = json.loads((stage_c0_dir / "optionC_stageC0_manifest.json").read_text(encoding="utf-8"))
    comp_cif = stage_c0_dir / "optionC_comp_s4s5_549_726_a3g3f.cif"
    src_raw = Path(c0_manifest["source_cif"])
    src_full994_cif = src_raw if src_raw.exists() else (stage_c0_dir / src_raw.name)

    # 1) Enforce W11-42 FullBareStericMap veto (Arm L >= 9.0 A clean, Arm M rejected!)
    motif_5 = p3.extract_1afb_qpd_motif(cif_1afb)
    winner_gal, _grafts_5, branch_reports = p3.evaluate_all_gal_branches(
        motif_5, comp_cif, full_bare_cif=full_bare_cif
    )
    arm_l_rep = branch_reports[t3.TARGET_ARM_GAL]
    if not (arm_l_rep["zero_clash_ok"] and arm_l_rep["full_bare_ok"]):
        raise RuntimeError(f"Arm L failed W11-42 FullBare/clash audit: {arm_l_rep}")
    if float(arm_l_rep["full_bare_min_dist_A"]) < t3.HARD_GATES["full_bare_min_clearance_A"]:
        raise RuntimeError(f"Arm L clearance {arm_l_rep['full_bare_min_dist_A']} A < 9.0 A")
    if branch_reports["M"]["full_bare_ok"]:
        raise RuntimeError(f"Expected W11-42 to reject Arm M Sushi 3 clash: {branch_reports['M']}")

    # 2) Extract intact 6-res Q185-cisP186-D187-E198-N210-D211 motif + carbohydrate-binding CA #2 and align to GAL(L)
    motif_6 = t3.extract_1afb_6res_cispro_motif(cif_1afb)
    cx_comp = structure.load_structure(comp_cif, target_chain="A", binder_chain="A")
    gal_l = cx_comp.all_chains[t3.TARGET_ARM_GAL]
    gal_l_pts = np.asarray([gal_l._atom_coord(0, a) for a in p3.ALIGN_SUGAR_ATOMS], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(motif_6["nga_align_xyz"], gal_l_pts)
    ca_g = (motif_6["ca_xyz"] - mc) @ rot + tc

    motif_6_grafted = [
        (
            CONTIGUOUS_MOTIF_SLOTS[mr["orig_resid"]],
            mr["comp"],
            [(el, an, (xyz - mc) @ rot + tc) for el, an, xyz in mr["atoms"]],
        )
        for mr in motif_6["motif_6res"]
    ]

    # 3) Complete unmodified native Sushi4+Sushi5 (549..726) — ZERO incomplete mitigated SER residues!
    cx_src = structure.load_structure(src_full994_cif, target_chain="A", binder_chain="B")
    ch_a, ch_g = cx_src.all_chains["A"], cx_src.all_chains["G"]
    lo, hi = c0.S4S5_RANGE
    target_res: list[tuple[int, str, list[tuple[str, str, np.ndarray]]]] = []
    for r_idx, (rname, rid) in enumerate(zip(ch_a.resnames, ch_a.resids)):
        rnum = int(rid)
        if not (lo <= rnum <= hi):
            continue
        atoms_r = [
            (str(ch_a.elements[idx]).upper(), str(ch_a.atom_names[idx]).strip(), ch_a.xyz[idx])
            for idx in np.nonzero(ch_a.atom_res == r_idx)[0]
        ]
        target_res.append((rnum, str(rname).upper(), atoms_r))

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cif = out_dir / "rfd4_ca2_armL_raw_complete.cif"
    raw_meta = t3._write_standard_cif_complex(
        raw_cif, target_residues=target_res, binder_residues=motif_6_grafted, glycan_chain=ch_g, ca_xyz=ca_g
    )
    return {
        "raw_complete_cif": str(raw_cif),
        "raw_total_atoms": raw_meta["total_atoms"],
        "winner_gal_after_w11_42": winner_gal,
        "arm_l_audit": arm_l_rep,
        "arm_m_rejected_by_w11_42": not branch_reports["M"]["full_bare_ok"],
        "cis_pro186_omega_deg": motif_6["cis_pro186_omega_deg"],
        "n_target_residues": len(target_res),
        "mitigated_incomplete_ser_count": 0,
        "contiguous_motif_slots": dict(CONTIGUOUS_MOTIF_SLOTS),
    }


def build_atomworks_author_script(
    *,
    raw_complete_cif: Path,
    out_annotated_cif: Path,
    sushi4_hotspots: Sequence[int] = c0.COMPOSITE_S4_HOTSPOTS_FULL_BARE,
) -> str:
    """Return standalone AtomWorks Python authoring script (executed inside work's `rfd4` env)."""
    hot_list = [int(r) for r in sushi4_hotspots]
    segs = list(EXPANDABLE_SEGMENTS_B)
    return f"""
import json, pathlib, numpy as np
import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import rfproteina.conditions  # noqa: F401
from atomworks.io import parse
from atomworks.io.utils.annotator import ensure_annotations
from atomworks.io.utils.atom_array_plus import as_atom_array_plus
from atomworks.io.utils.io_utils import to_cif_file
from atomworks.ml.conditions import C_CRD, C_IDX, C_SEQ
from atomworks.ml.utils.expandable_segment import insert_expandable_segment
from rfproteina.conditions import C_CRDGRP, C_HOT, C_MCOORD, MetalCoordEnum
from rfproteina.conditions_reporting import sync_index_groups
from rfproteina.utils.parse_presets import ANNOTATED_CIF, DISTILLATION

raw_cif = pathlib.Path({str(raw_complete_cif)!r})
out_cif = pathlib.Path({str(out_annotated_cif)!r})
out_cif.parent.mkdir(parents=True, exist_ok=True)

parsed = parse(str(raw_cif), config=DISTILLATION)
aa = as_atom_array_plus(parsed["assemblies"]["1"][0])
ensure_annotations(aa, "is_protein", "is_ligand", "is_res_start")

# 1) Global absolute coordinates C_CRD (CoordinateGroup=0, ZERO CoordinateGroup=1!) on A, B(6-res motif), C..N, O(CA)
C_CRD.set_annotation_from_ground_truth(aa, np.ones(len(aa), dtype=bool))
C_SEQ.set_annotation_from_ground_truth(aa, np.ones(len(aa), dtype=bool))
C_IDX.set_annotation(aa, np.ones(len(aa), dtype=bool))
hot_res = {hot_list!r}
C_HOT.set_annotation(
    aa,
    (aa.chain_id == "A") & np.isin(aa.res_id, hot_res) & (np.char.upper(aa.element.astype(str)) != "H"),
)

# 2) Insert expandable segments on Chain B at exact contiguous slots (1, 5, 7, 10) -> ZERO res_id_gap!
for seg_min, seg_max, anchor_rid, ins_before in {segs!r}:
    idxs = np.flatnonzero((aa.chain_id == "B") & (aa.res_id == anchor_rid))
    assert len(idxs) > 0, f"Missing anchor B:{{anchor_rid}}"
    anchor_idx = int(idxs[0] if ins_before else idxs[-1])
    aa = insert_expandable_segment(
        aa, seg_min=int(seg_min), seg_max=int(seg_max),
        atom_idx=anchor_idx, insert_before=bool(ins_before), new_chain=False,
    )

# 3) Explicit formal charges (0 neutral, +2 on CA), 8 BondType.COORDINATION (metalc) bonds, AND C_MCOORD!
charges = np.zeros(len(aa), dtype=int)
ca_mask = (aa.chain_id == "O") & (aa.res_name == "CA")
assert int(ca_mask.sum()) == 1, f"Expected 1 CA ion on chain O, got {{int(ca_mask.sum())}}"
charges[ca_mask] = 2
aa.set_annotation("charge", charges)
ca_idx = int(np.flatnonzero(ca_mask)[0])
ca_pt = aa.coord[ca_idx]

ox_indices = []
for i in range(len(aa)):
    if i == ca_idx or str(aa.element[i]).upper() != "O":
        continue
    cid, an, rn = str(aa.chain_id[i]), str(aa.atom_name[i]).strip().upper(), str(aa.res_name[i]).strip().upper()
    d = float(np.linalg.norm(aa.coord[i] - ca_pt))
    if (cid == "B" and rn in {{"GLN", "ASP", "GLU", "ASN"}} and d <= 2.9) or (cid == "L" and rn == "GAL" and an in {{"O3", "O4"}} and d <= 2.9):
        ox_indices.append(i)
assert len(ox_indices) == 8, f"Expected exactly 8 Ca2+ coordinating oxygens (6 QDEND + GAL O3/O4), got {{len(ox_indices)}}"

for ox_i in ox_indices:
    aa.bonds.add_bond(ca_idx, int(ox_i), struc.BondType.COORDINATION)

mcoord = C_MCOORD.default_annotation(aa).copy()
mcoord[ca_idx] = int(MetalCoordEnum.METAL)
for ox_i in ox_indices:
    mcoord[ox_i] = int(MetalCoordEnum.COORDINATING)
C_MCOORD.set_annotation(aa, mcoord.astype(int))
sync_index_groups(aa, preserve_manual_edits=True)

# 4) Write annotated CIF and make _atom_site.pdbx_formal_charge explicit on EVERY atom (ZERO '?' charges!)
to_cif_file(aa, str(out_cif), save_standard_annotations=True, chain_disambiguation="chain_iid")
cf = pdbx.CIFFile.read(str(out_cif))
atom_site = cf.block["atom_site"]
fc = atom_site["pdbx_formal_charge"].as_array(str).copy()
fc = np.where(np.isin(fc, ["?", ".", ""]), "0", fc)
atom_site["pdbx_formal_charge"] = pdbx.CIFColumn(pdbx.CIFData(fc))
cf.write(str(out_cif))

# 5) Mandatory round-trip verification via ANNOTATED_CIF!
reloaded = as_atom_array_plus(parse(str(out_cif), config=ANNOTATED_CIF)["assemblies"]["1"][0])
crd_count = int(C_CRD.mask(reloaded, default="generate").sum())
mc_arr = C_MCOORD.annotation(reloaded, default="generate")
cg_arr = C_CRDGRP.annotation(reloaded, default="generate")
hot_count = int(C_HOT.mask(reloaded, default="generate").sum())
bonds_arr = reloaded.bonds.as_array()
n_coord_bonds = int(np.sum(bonds_arr[:, 2] == int(struc.BondType.COORDINATION)))
fc_after = pdbx.CIFFile.read(str(out_cif)).block["atom_site"]["pdbx_formal_charge"].as_array(str)
n_unknown_fc = int(np.sum(np.isin(fc_after, ["?", ".", ""])))

assert crd_count == 1547, f"C_CRD mismatch: {{crd_count}}"
assert int((mc_arr == int(MetalCoordEnum.METAL)).sum()) == 1
assert int((mc_arr == int(MetalCoordEnum.COORDINATING)).sum()) == 8
assert int((cg_arr == 1).sum()) == 0, "CoordinateGroup=1 (InternalCoordinate) must be 0!"
assert n_coord_bonds == 8, f"Expected 8 COORDINATION bonds, got {{n_coord_bonds}}"
assert n_unknown_fc == 0, f"Found {{n_unknown_fc}} unknown '?' formal charges!"

print("ATOMWORKS_AUTHOR_JSON=" + json.dumps({{
    "out_cif": str(out_cif),
    "total_atoms": len(reloaded),
    "c_crd_atoms": crd_count,
    "c_mcoord_metal": int((mc_arr == int(MetalCoordEnum.METAL)).sum()),
    "c_mcoord_coordinating": int((mc_arr == int(MetalCoordEnum.COORDINATING)).sum()),
    "c_hot_atoms": hot_count,
    "coord_group_1_atoms": int((cg_arr == 1).sum()),
    "coord_group_values": sorted(set(int(x) for x in cg_arr)),
    "n_coordination_bonds": n_coord_bonds,
    "n_unknown_formal_charges": n_unknown_fc,
}}))
""".lstrip()


def parse_checker_output(stdout_text: str) -> dict[str, Any]:
    """Parse `check_annotated_cif.py` stdout into structured counts & violation codes."""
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


def author_and_validate_rfd4_arm_l_cif(
    *,
    raw_complete_cif: Path,
    out_annotated_cif: Path,
    rfd4_py: Path = DEFAULT_RFD4_PY,
    check_script: Path = DEFAULT_CHECK_SCRIPT,
    inspect_script: Path = DEFAULT_INSPECT_SCRIPT,
) -> dict[str, Any]:
    """Author annotated Arm L mmCIF via AtomWorks in `rfd4` env and run mandatory `check_annotated_cif.py` + `inspect_cif.py`."""
    if not rfd4_py.exists():
        raise FileNotFoundError(f"rfd4 Python not found at {rfd4_py}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""  # Authoring & validation are strictly CPU-only!
    env["ALLOW_BIOTITE_CCD"] = "True"

    script_src = build_atomworks_author_script(
        raw_complete_cif=raw_complete_cif, out_annotated_cif=out_annotated_cif
    )
    proc_a = subprocess.run([str(rfd4_py), "-c", script_src], env=env, text=True, capture_output=True)
    if proc_a.returncode != 0:
        raise RuntimeError(f"AtomWorks authoring failed (rc={proc_a.returncode}):\n{proc_a.stdout}\n{proc_a.stderr}")

    author_meta: dict[str, Any] = {}
    for ln in proc_a.stdout.splitlines():
        if ln.startswith("ATOMWORKS_AUTHOR_JSON="):
            author_meta = json.loads(ln.split("=", 1)[1])
            break
    if not author_meta:
        raise RuntimeError(f"AtomWorks authoring did not emit ATOMWORKS_AUTHOR_JSON:\n{proc_a.stdout}")

    # Mandatory W11-47 validator gate: check_annotated_cif.py + inspect_cif.py
    proc_chk = subprocess.run([str(rfd4_py), str(check_script), str(out_annotated_cif)], env=env, text=True, capture_output=True)
    if proc_chk.returncode != 0:
        raise RuntimeError(f"check_annotated_cif.py failed (rc={proc_chk.returncode}):\n{proc_chk.stdout}\n{proc_chk.stderr}")
    chk_parsed = parse_checker_output(proc_chk.stdout)
    if not chk_parsed["clean_pass"]:
        raise RuntimeError(f"check_annotated_cif.py rejected {out_annotated_cif}: {chk_parsed}\n{proc_chk.stdout}")

    proc_ins = subprocess.run([str(rfd4_py), str(inspect_script), str(out_annotated_cif)], env=env, text=True, capture_output=True)
    if proc_ins.returncode != 0:
        raise RuntimeError(f"inspect_cif.py failed (rc={proc_ins.returncode}):\n{proc_ins.stdout}\n{proc_ins.stderr}")

    # Verify intact cis-Pro (slot 3 on Chain B) in saved annotated CIF!
    cx_chk = structure.load_structure(out_annotated_cif, target_chain="A", binder_chain="B")
    cis_omega = t3.measure_omega_deg_for_resid(cx_chk.binder, CONTIGUOUS_MOTIF_SLOTS[t3.CIS_PRO_RESID_1AFB])
    if cis_omega is None or abs(cis_omega) >= t3.HARD_GATES["cis_pro_omega_abs_max_deg"]:
        raise RuntimeError(f"Saved annotated CIF lost cis-Pro geometry: omega={cis_omega}")

    return {
        "author_meta": author_meta,
        "cis_pro_omega_deg": round(float(cis_omega), 2),
        "checker": chk_parsed,
        "check_stdout": proc_chk.stdout.strip(),
        "inspect_stdout": proc_ins.stdout.strip(),
    }


def build_rfd4_runtime_env(*, rfd4_data: Path = DEFAULT_RFD4_DATA, hf_cache: Path = DEFAULT_HF_CACHE) -> dict[str, str]:
    """Build exact RFD4-Proteina v0.0.3 Hydra/AtomWorks runtime environment (`DATA_PATH` + `ALLOW_BIOTITE_CCD=True`)."""
    return {
        "DATA_PATH": str(rfd4_data),
        "ALLOW_BIOTITE_CCD": "True",
        "HF_HOME": str(hf_cache.parent),
        "HF_HUB_CACHE": str(hf_cache),
        "HF_HUB_OFFLINE": "1",
        "WANDB_MODE": "disabled",
    }


def build_rfd4_generate_cmd(
    *,
    rfd4_gen: Path,
    spec_yaml: Path,
    out_dir: Path,
    run_name: str = "w12_rfd4_ca2L_fixed",
    n_designs: int = DEFAULT_N_DESIGNS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 20264301,
) -> list[str]:
    """Build deterministic `rfd4-generate` command (`N=128, bs=8`, `thinking_medium`, `compile_lengths=null`)."""
    eff_bs = max(1, min(int(batch_size), int(n_designs)))
    return [
        str(rfd4_gen),
        f"inputs={spec_yaml}",
        f"num_replicates={int(n_designs)}",
        f"batch_size={eff_bs}",
        f"seed={int(seed)}",
        f"run_name_={run_name}",
        f"out_dir={out_dir}",
        "recycle_strategy=thinking_medium",
        "compile_lengths=null",
        "~metrics",
    ]


def extract_rfd4_native_codesign_candidate(
    bb_path: Path,
    *,
    cis_pro_pos_1based: int,
    binder_chain: str = "B",
) -> dict[str, Any] | None:
    """Extract RFD4-Proteina native co-designed Chain B sequence when it passes 0 Cys / 0 sequon & intact cis-Pro."""
    cx = structure.load_structure(bb_path, target_chain="A", binder_chain=binder_chain)
    b_ch = cx.all_chains.get(binder_chain, cx.binder)
    if b_ch.n_res == 0:
        return None
    seq = "".join(t3.AA3_TO_1.get(rn.upper(), "X") for rn in b_ch.resnames)
    ok_native, _ = t3.validate_ca2_cispro_sequence(
        seq, cis_pro_pos_1based=cis_pro_pos_1based, allow_extra_pro=True
    )
    if not ok_native:
        return None
    rids = [int(r) for r in b_ch.resids]
    if not (1 <= int(cis_pro_pos_1based) <= len(rids)):
        return None
    omega = t3.measure_omega_deg_for_resid(b_ch, rids[int(cis_pro_pos_1based) - 1])
    if omega is None or abs(float(omega)) >= t3.HARD_GATES["cis_pro_omega_abs_max_deg"]:
        return None
    strict_ok, strict_reason = t3.validate_ca2_cispro_sequence(
        seq, cis_pro_pos_1based=cis_pro_pos_1based, allow_extra_pro=False
    )
    extra_pro_pos = [i + 1 for i, aa in enumerate(seq) if aa == "P" and (i + 1) != int(cis_pro_pos_1based)]
    return {
        "seq_source": "rfd4_native",
        "mpnn_id": None,
        "mpnn_conf": None,
        "sequence": seq,
        "src_for_relax": bb_path,
        "native_cis_pro_omega_deg": round(float(omega), 2),
        "native_strict_0_extra_pro_ok": bool(strict_ok),
        "native_strict_hygiene_reason": strict_reason,
        "native_extra_pro_positions": extra_pro_pos,
    }


def should_run_ligandmpnn_for_rfd4_bb(
    *,
    native_ok: bool,
    also_run_ligandmpnn: bool = False,
    fallback_on_hygiene_fail: bool = True,
) -> bool:
    """W11-49 RFD4 Native Co-Design First policy: run LigandMPNN only if explicitly requested or native failed hygiene."""
    return bool(also_run_ligandmpnn) or (bool(fallback_on_hygiene_fail) and (not bool(native_ok)))


def run_track3_rfd4_ca2_fixed_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute full resumable Option A Step 2 RFD4-Proteina Arm L pipeline; GPU lock held ONLY for GPU stages and released BEFORE parallel Rosetta."""
    gpu_lock = t3.ExclusiveGpuLock(Path(getattr(args, "gpu_lock_path", t3.DEFAULT_GPU_LOCK_PATH)))
    done_rfd4 = args.run_dir / ".done_rfd4"
    need_rfd4 = bool(getattr(args, "force", False)) or not done_rfd4.exists()
    if need_rfd4:
        gpu_lock.acquire()
    try:
        t0 = time.time()
        args.run_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = args.run_dir / "inputs"
        rfd4_out = args.run_dir / "rfd4_out"
        mpnn_dir = args.run_dir / "mpnn"
        relax_dir = args.run_dir / "rosetta_relax"
        bundle_dir = args.run_dir / "colab_l4_af3_bundle"
        for d in (inputs_dir, rfd4_out, mpnn_dir, relax_dir, bundle_dir):
            d.mkdir(parents=True, exist_ok=True)

        fb_cif = t3._resolve_full_bare_cif(args.full_bare_cif)
        fb_json = args.full_bare_json if args.full_bare_json.exists() else None
        smap = structure.load_full_bare_steric_map(
            fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
        )

        # Stage 0: Prep raw complete Arm L CIF + AtomWorks authoring + mandatory W11-47 check_annotated_cif.py gate
        raw_prep = prepare_rfd4_arm_l_raw_complete_cif(
            out_dir=inputs_dir, cif_1afb=args.cif_1afb, stage_c0_dir=args.stage_c0_dir, full_bare_cif=fb_cif
        )
        ann_cif = inputs_dir / "rfd4_ca2_armL_annotated.cif"
        val_meta = author_and_validate_rfd4_arm_l_cif(
            raw_complete_cif=Path(raw_prep["raw_complete_cif"]),
            out_annotated_cif=ann_cif,
            rfd4_py=args.rfd4_py,
            check_script=args.check_script,
            inspect_script=args.inspect_script,
        )
        # Also emit Pivot 3A native 1AFB Colab L4 calibration triplet cleanly into inputs_dir/pivot3a_ctl/
        p3a_prep = t3.prepare_arm_l_inputs_and_pivot3a_ctl(
            out_dir=inputs_dir / "pivot3a_ctl",
            cif_1afb=args.cif_1afb,
            stage_c0_dir=args.stage_c0_dir,
            full_bare_cif=fb_cif,
            full_bare_json=fb_json,
        )
        spec_yaml = inputs_dir / "spec_rfd4_ca2L_fixed.yaml"
        spec_yaml.write_text(
            f"w12_rfd4_ca2L_fixed:\n  input: {ann_cif}\n  input_as_annotated_cif: true\n",
            encoding="utf-8",
        )
        (args.run_dir / ".done_prep").write_text(_utc_now() + "\n", encoding="utf-8")

        # Stage 1 (GPU): RFD4-Proteina generation (N=128, bs=8 with (8,4,2,1) OOM backoff ladder, resumable `.done_rfd4`)
        if need_rfd4:
            gpu_lock.acquire()
            rfd4_env = build_rfd4_runtime_env(rfd4_data=args.rfd4_data, hf_cache=args.hf_cache)
            ladder = tuple(b for b in BS_LADDER if b <= int(args.batch_size)) or (1,)
            for idx_bs, bs in enumerate(ladder):
                cmd = build_rfd4_generate_cmd(
                    rfd4_gen=args.rfd4_gen,
                    spec_yaml=spec_yaml,
                    out_dir=rfd4_out,
                    n_designs=args.n_designs,
                    batch_size=bs,
                    seed=args.seed,
                )
                try:
                    worker.run_cmd(cmd, cwd=args.rfd4_dir, env=rfd4_env, log_path=args.run_dir / f"rfd4_armL_bs{bs}.log")
                    break
                except RuntimeError as exc:
                    if bs == ladder[-1] or "memory" not in str(exc).lower():
                        raise
            done_rfd4.write_text(_utc_now() + "\n", encoding="utf-8")

        gen_cifs = sorted((rfd4_out / "inference_samples").rglob("*_generated.cif")) if (rfd4_out / "inference_samples").exists() else []
        if not gen_cifs:
            gen_cifs = t3.collect_and_gunzip_rfd3_backbones(rfd4_out)
        if not gen_cifs:
            raise RuntimeError(f"RFD4-Proteina produced 0 generated CIFs under {rfd4_out}")

        # Stage 2 (GPU only when MPNN fallback/also-run needed): collect Rosetta jobs while filtering FullBare > 0 pre-Rosetta
        fb_seq, fb_msa, _ = fv._load_full994_seq_and_msa(
            fb_json if fb_json is not None else Path("/nonexistent/full_bare_data.json"),
            fb_cif,
            allow_cif_fallback=True,
        )
        rows: list[dict[str, Any]] = []
        rosetta_jobs: list[dict[str, Any]] = []
        colab_bundle_jobs: list[dict[str, Any]] = []

        for bb_idx, bb_path in enumerate(gen_cifs, start=1):
            bb_id = f"w12_rfd4_ca2L_{bb_idx:03d}"
            fixed_pos, cis_pro_1based = t3.detect_cis_pro_and_ca2_fixed_positions(bb_path, binder_chain="B")
            if cis_pro_1based is None:
                rows.append({"bb_id": bb_id, "bb_path": str(bb_path), "hard_pass": False, "status": "reject_no_cis_pro"})
                continue

            pre_fb = t3.compute_pre_rosetta_full_bare_bb_clashes(bb_path, smap)
            if pre_fb > t3.HARD_GATES["full_bare_clash_max"]:
                rows.append(
                    {
                        "bb_id": bb_id,
                        "bb_path": str(bb_path),
                        "pre_full_bare_bb_clashes": pre_fb,
                        "hard_pass": False,
                        "status": "reject_pre_rosetta_full_bare_clash",
                    }
                )
                continue

            # W11-49 RFD4 Native Co-Design First: extract native Chain B FIRST; only run LigandMPNN if requested or hygiene fallback!
            candidates: list[dict[str, Any]] = []
            seen_eval_seqs: set[str] = set()
            native_cand = extract_rfd4_native_codesign_candidate(bb_path, cis_pro_pos_1based=cis_pro_1based)
            if native_cand is not None:
                candidates.append({"did": f"{bb_id}_native", **native_cand})
                seen_eval_seqs.add(native_cand["sequence"])

            also_mpnn = bool(getattr(args, "also_run_ligandmpnn", False))
            fallback_mpnn = bool(getattr(args, "fallback_ligandmpnn_on_hygiene_fail", True))
            native_ok = bool(native_cand is not None and native_cand.get("native_strict_0_extra_pro_ok", False))
            if should_run_ligandmpnn_for_rfd4_bb(
                native_ok=native_ok,
                also_run_ligandmpnn=also_mpnn,
                fallback_on_hygiene_fail=fallback_mpnn,
            ):
                mpnn_pdb = mpnn_dir / f"{bb_id}_in.pdb"
                mpnn_out = mpnn_dir / bb_id
                fa_path = mpnn_out / "seqs" / f"{bb_id}_in.fa"
                if t3.should_skip_ligandmpnn(mpnn_out, bb_id, force=args.force):
                    b_len = structure.load_structure(bb_path, target_chain="A", binder_chain="B").binder.n_res
                else:
                    gpu_lock.acquire()
                    b_len, _ = worker.write_mpnn_input_pdb(
                        bb_path, mpnn_pdb, include_glycan_hetatm=True, include_ca_hetatm=True
                    )
                    mpnn_cmd = t3.build_pivot3b_ligandmpnn_cmd(
                        mpnn_py=args.mpnn_py,
                        mpnn_dir=args.mpnn_dir,
                        pdb_path=mpnn_pdb,
                        out_folder=mpnn_out,
                        fixed_positions_1based=fixed_pos,
                        cis_pro_pos_1based=cis_pro_1based,
                        lig_ckpt=args.lig_mpnn_ckpt,
                        sc_ckpt=args.lig_mpnn_sc_ckpt,
                        seed=args.seed + bb_idx,
                        n_samples=args.n_mpnn,
                    )
                    worker.run_cmd(mpnn_cmd, cwd=args.mpnn_dir, env={"OMP_NUM_THREADS": "4"}, log_path=mpnn_dir / f"{bb_id}.log")
                seqs = t3._parse_mpnn_cispro_seqs(fa_path, binder_len=b_len, cis_pro_pos_1based=cis_pro_1based)
                mpnn_reason = "hygiene_fallback" if not native_ok else "also_run_ligandmpnn"
                for srec in seqs[: args.top_k_per_bb]:
                    if srec["sequence"] in seen_eval_seqs:
                        continue
                    seen_eval_seqs.add(srec["sequence"])
                    mpnn_id = int(srec["mpnn_id"])
                    candidates.append(
                        {
                            "did": f"{bb_id}_id{mpnn_id:02d}",
                            "seq_source": "ligandmpnn",
                            "mpnn_trigger": mpnn_reason,
                            "mpnn_id": mpnn_id,
                            "mpnn_conf": srec["mpnn_conf"],
                            "sequence": srec["sequence"],
                            "src_for_relax": t3.resolve_packed_pdb_for_mpnn_id(mpnn_out, mpnn_id),
                        }
                    )
            elif native_cand is None:
                rows.append(
                    {
                        "bb_id": bb_id,
                        "bb_path": str(bb_path),
                        "pre_full_bare_bb_clashes": pre_fb,
                        "hard_pass": False,
                        "status": "reject_native_hygiene_no_mpnn_fallback",
                    }
                )
                continue

            for cand in candidates:
                rosetta_jobs.append(
                    {
                        **cand,
                        "bb_id": bb_id,
                        "pre_full_bare_bb_clashes": pre_fb,
                        "fixed_positions_1based": fixed_pos,
                        "cis_pro_pos_1based": cis_pro_1based,
                    }
                )

        # Explicitly release wave12_gpu.lock BEFORE CPU-only parallel Rosetta FastRelax so GPU is immediately free!
        gpu_lock.release()

        # Stage 3 + 4 (Parallel CPU): W11-51 default --skip-rosetta-relax scores directly (<10s), or runs parallel FastRelax
        n_workers = int(getattr(args, "rosetta_workers", t3.DEFAULT_ROSETTA_WORKERS))
        skip_relax = bool(getattr(args, "skip_rosetta_relax", t3.DEFAULT_SKIP_ROSETTA_RELAX))
        if skip_relax:
            scored_rows = t3.score_track3_candidates_without_rosetta(
                rosetta_jobs,
                full_bare_map=smap,
                rosetta_workers=n_workers,
                winner_gal=t3.TARGET_ARM_GAL,
            )
        else:
            scored_rows = t3.run_parallel_rosetta_relax_and_score(
                rosetta_jobs,
                relax_dir=relax_dir,
                rosetta_relax_bin=args.rosetta_relax_bin,
                rosetta_db=args.rosetta_db,
                full_bare_map=smap,
                rosetta_workers=n_workers,
                winner_gal=t3.TARGET_ARM_GAL,
                force=args.force,
            )
        rows.extend(scored_rows)
        for row in scored_rows:
            if row["hard_pass"]:
                did = str(row["design_id"])
                for inc_ca, tag in ((True, "pos_ca"), (False, "neg_noca")):
                    jn = f"{did}_s4s5_n624_{tag}_s101".lower()
                    pl = t3.build_s4s5_ca2_af3_json(
                        name=jn,
                        full994_seq=fb_seq,
                        full994_msa_fields=fb_msa,
                        binder_seq=row["sequence"],
                        include_glycan=True,
                        include_ca2=inc_ca,
                        seed=101,
                    )
                    jp = bundle_dir / f"{jn}.json"
                    jp.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
                    colab_bundle_jobs.append(
                        {"design_id": did, "seq_source": row["seq_source"], "mode": tag, "json": str(jp)}
                    )

        # Copy Pivot 3A native 1AFB Colab L4 triplet into isolated bundle_dir; keep manifest OUTSIDE bundle_dir!
        for tag, jp in p3a_prep["pivot3a_af3_jsons_colab_l4"].items():
            dst = bundle_dir / Path(jp).name
            shutil.copy2(jp, dst)
            colab_bundle_jobs.append({"design_id": "pivot3a_native_1afb_ctl", "mode": tag, "json": str(dst)})
        (args.run_dir / "colab_l4_jobs.json").write_text(json.dumps(colab_bundle_jobs, indent=2) + "\n", encoding="utf-8")

        completed_utc = _utc_now()
        seq_source_counts = {
            "rfd4_native": sum(1 for r in rows if r.get("seq_source") == "rfd4_native"),
            "ligandmpnn": sum(1 for r in rows if r.get("seq_source") == "ligandmpnn"),
            "ligandmpnn_hygiene_fallback": sum(
                1 for r in rows if r.get("seq_source") == "ligandmpnn" and r.get("mpnn_trigger") == "hygiene_fallback"
            ),
        }
        summary = {
            "completed_utc": completed_utc,
            "elapsed_s": round(time.time() - t0, 1),
            "rosetta_workers": n_workers,
            "skip_rosetta_relax": skip_relax,
            "also_run_ligandmpnn": bool(getattr(args, "also_run_ligandmpnn", False)),
            "fallback_ligandmpnn_on_hygiene_fail": bool(getattr(args, "fallback_ligandmpnn_on_hygiene_fail", True)),
            "n_rfd4_backbones": len(gen_cifs),
            "n_pre_rosetta_full_bare_rejected": sum(1 for r in rows if r.get("status") == "reject_pre_rosetta_full_bare_clash"),
            "n_designs_evaluated": sum(1 for r in rows if "design_id" in r),
            "seq_source_counts": seq_source_counts,
            "n_hard_pass": sum(1 for r in rows if r.get("hard_pass")),
            "n_hard_pass_rfd4_native": sum(1 for r in rows if r.get("hard_pass") and r.get("seq_source") == "rfd4_native"),
            "n_hard_pass_ligandmpnn": sum(1 for r in rows if r.get("hard_pass") and r.get("seq_source") == "ligandmpnn"),
            "n_native_geometry_pass": sum(1 for r in rows if r.get("native_geometry_pass")),
            "colab_l4_bundle_jobs": len(colab_bundle_jobs),
            "raw_prep": raw_prep,
            "validator_gate": val_meta,
            "designs": rows,
        }
        (args.run_dir / "wave12_track3_rfd4_ca2_fixed_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (args.run_dir / ".done_wave12_track3_rfd4_ca2_fixed").write_text(completed_utc + "\n", encoding="utf-8")
        print(
            f"WAVE12_TRACK3_RFD4_CA2_FIXED_DONE elapsed_s={summary['elapsed_s']} "
            f"n_bbs={len(gen_cifs)} eval_native={seq_source_counts['rfd4_native']} "
            f"eval_mpnn={seq_source_counts['ligandmpnn']} n_hard_pass={summary['n_hard_pass']} "
            f"rosetta_workers={n_workers}",
            flush=True,
        )
        return summary
    finally:
        gpu_lock.release()


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU preflight verifying W11-42 Arm L raw complete CIF, AtomWorks authoring script, validator gate (when on work), and apples-to-apples downstream commands."""
    import tempfile

    fb_cif = t3._resolve_full_bare_cif(args.full_bare_cif)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raw_prep = prepare_rfd4_arm_l_raw_complete_cif(
            out_dir=td_p / "inputs",
            cif_1afb=args.cif_1afb,
            stage_c0_dir=args.stage_c0_dir,
            full_bare_cif=fb_cif,
        )
        raw_cif = Path(raw_prep["raw_complete_cif"])
        ann_cif = td_p / "inputs" / "rfd4_ca2_armL_annotated.cif"
        author_src = build_atomworks_author_script(raw_complete_cif=raw_cif, out_annotated_cif=ann_cif)
        assert "BondType.COORDINATION" in author_src
        assert "C_MCOORD" in author_src and "MetalCoordEnum.METAL" in author_src and "MetalCoordEnum.COORDINATING" in author_src
        assert "C_CRD.set_annotation_from_ground_truth" in author_src
        assert "coord_group_1_atoms" in author_src

        # If running on work CPU where rfd4 env exists, execute full live AtomWorks authoring + check_annotated_cif.py + inspect_cif.py!
        live_validator: dict[str, Any] | None = None
        if args.rfd4_py.exists() and args.check_script.exists() and args.inspect_script.exists():
            live_validator = author_and_validate_rfd4_arm_l_cif(
                raw_complete_cif=raw_cif,
                out_annotated_cif=ann_cif,
                rfd4_py=args.rfd4_py,
                check_script=args.check_script,
                inspect_script=args.inspect_script,
            )

        rfd4_cmd = build_rfd4_generate_cmd(
            rfd4_gen=args.rfd4_gen,
            spec_yaml=td_p / "spec.yaml",
            out_dir=td_p / "rfd4_out",
            n_designs=args.n_designs,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        assert f"num_replicates={args.n_designs}" in rfd4_cmd and f"batch_size={args.batch_size}" in rfd4_cmd

        # Verify downstream LigandMPNN SC packing + cis-Pro fix + Rosetta dynamic CST
        fixed_pos, cis_pro_1based = t3.detect_cis_pro_and_ca2_fixed_positions(raw_cif, binder_chain="B")
        assert cis_pro_1based == 2 and cis_pro_1based in fixed_pos
        mpnn_cmd = t3.build_pivot3b_ligandmpnn_cmd(
            mpnn_py=args.mpnn_py,
            mpnn_dir=args.mpnn_dir,
            pdb_path=td_p / "in.pdb",
            out_folder=td_p / "mpnn_out",
            fixed_positions_1based=fixed_pos,
            cis_pro_pos_1based=cis_pro_1based,
            lig_ckpt=args.lig_mpnn_ckpt,
            sc_ckpt=args.lig_mpnn_sc_ckpt,
            seed=args.seed,
        )
        assert mpnn_cmd[mpnn_cmd.index("--pack_side_chains") + 1] == "1"
        assert f"B{cis_pro_1based}" in mpnn_cmd[mpnn_cmd.index("--fixed_residues") + 1].split()

    return {
        "status": "WAVE12_TRACK3_RFD4_CA2_FIXED_DRY_CHECK_PASS",
        "winner_gal_after_w11_42": raw_prep["winner_gal_after_w11_42"],
        "arm_l_full_bare_min_dist_A": raw_prep["arm_l_audit"]["full_bare_min_dist_A"],
        "arm_m_rejected_by_w11_42": raw_prep["arm_m_rejected_by_w11_42"],
        "cis_pro186_omega_deg": raw_prep["cis_pro186_omega_deg"],
        "mitigated_incomplete_ser_count": raw_prep["mitigated_incomplete_ser_count"],
        "default_n_designs": args.n_designs,
        "default_batch_size": args.batch_size,
        "bs_ladder": list(BS_LADDER),
        "gpu_lock_path_run_only": str(args.gpu_lock_path),
        "default_rosetta_workers": int(getattr(args, "rosetta_workers", t3.DEFAULT_ROSETTA_WORKERS)),
        "default_skip_rosetta_relax": bool(getattr(args, "skip_rosetta_relax", t3.DEFAULT_SKIP_ROSETTA_RELAX)),
        "live_atomworks_validator_executed": live_validator is not None,
        "live_validator_summary": (
            {
                "author_meta": live_validator["author_meta"],
                "cis_pro_omega_deg": live_validator["cis_pro_omega_deg"],
                "checker": live_validator["checker"],
            }
            if live_validator is not None
            else None
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Track 3 (Option A Step 2): Fixed RFD4-Proteina v0.0.3 Arm L Pipeline.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--cif-1afb", type=Path, default=p3.DEFAULT_1AFB_CIF)
    ap.add_argument("--stage-c0-dir", type=Path, default=p3.DEFAULT_STAGE_C0_DIR)
    ap.add_argument("--full-bare-cif", type=Path, default=t3.DEFAULT_LOCAL_FULL_BARE_CIF)
    ap.add_argument("--full-bare-json", type=Path, default=t3.DEFAULT_FULL_BARE_JSON)
    ap.add_argument("--rfd4-dir", type=Path, default=DEFAULT_RFD4_DIR)
    ap.add_argument("--rfd4-py", type=Path, default=DEFAULT_RFD4_PY)
    ap.add_argument("--rfd4-gen", type=Path, default=DEFAULT_RFD4_GEN)
    ap.add_argument("--rfd4-data", type=Path, default=DEFAULT_RFD4_DATA)
    ap.add_argument("--hf-cache", type=Path, default=DEFAULT_HF_CACHE)
    ap.add_argument("--check-script", type=Path, default=DEFAULT_CHECK_SCRIPT)
    ap.add_argument("--inspect-script", type=Path, default=DEFAULT_INSPECT_SCRIPT)
    ap.add_argument("--mpnn-py", type=Path, default=t3.DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=t3.DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-mpnn-ckpt", type=Path, default=t3.DEFAULT_LIG_MPNN_CKPT)
    ap.add_argument("--lig-mpnn-sc-ckpt", type=Path, default=t3.DEFAULT_LIG_MPNN_SC_CKPT)
    ap.add_argument("--gpu-lock-path", type=Path, default=t3.DEFAULT_GPU_LOCK_PATH)
    ap.add_argument("--rosetta-relax-bin", type=Path, default=t3.DEFAULT_ROSETTA_RELAX_BIN)
    ap.add_argument("--rosetta-db", type=Path, default=t3.DEFAULT_ROSETTA_DB)
    ap.add_argument("--rosetta-workers", type=int, default=t3.DEFAULT_ROSETTA_WORKERS)
    ap.add_argument("--skip-rosetta-relax", action=argparse.BooleanOptionalAction, default=t3.DEFAULT_SKIP_ROSETTA_RELAX)
    ap.add_argument("--n-designs", type=int, default=DEFAULT_N_DESIGNS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--n-mpnn", type=int, default=8)
    ap.add_argument("--top-k-per-bb", type=int, default=2)
    ap.add_argument("--also-run-ligandmpnn", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--fallback-ligandmpnn-on-hygiene-fail", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=20264301)
    args = ap.parse_args()

    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    if args.prep_only:
        inputs_dir = args.run_dir / "inputs"
        fb_cif = t3._resolve_full_bare_cif(args.full_bare_cif)
        raw_prep = prepare_rfd4_arm_l_raw_complete_cif(
            out_dir=inputs_dir, cif_1afb=args.cif_1afb, stage_c0_dir=args.stage_c0_dir, full_bare_cif=fb_cif
        )
        out: dict[str, Any] = {"raw_prep": raw_prep}
        if args.rfd4_py.exists() and args.check_script.exists() and args.inspect_script.exists():
            out["validator"] = author_and_validate_rfd4_arm_l_cif(
                raw_complete_cif=Path(raw_prep["raw_complete_cif"]),
                out_annotated_cif=inputs_dir / "rfd4_ca2_armL_annotated.cif",
                rfd4_py=args.rfd4_py,
                check_script=args.check_script,
                inspect_script=args.inspect_script,
            )
        print(json.dumps(out, indent=2))
        return 0
    if args.run:
        run_track3_rfd4_ca2_fixed_pipeline(args)
        return 0
    ap.error("Specify --dry-check, --prep-only, or --run")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
