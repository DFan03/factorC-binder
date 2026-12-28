#!/usr/bin/env python3
"""Append the 3 thick-core trimer winners + 3 matched Mo monomers (17..22) to the wet-lab panel."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR_DEFAULT = REPO_ROOT / "results" / "wetlab_testable_panel_2026-12-02"
THICK_CORE_PSE_DIR_DEFAULT = REPO_ROOT / "results" / "thick_core_trimers_2026-12-02"
DEFAULT_PYMOL_PYTHON = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")
WORK_REPO = "<DATA_ROOT>/protein-design"

HIS6_CTERM_TAG = "GSHHHHHH"
SEQUON_RE = re.compile(r"(?=(N[^P][ST]))")

AA_FRAGMENT_MAP: dict[str, str] = {
    "G": "gly",
    "S": "ser",
    "H": "his",
}

AA_WEIGHTS: dict[str, float] = {
    "A": 71.0788,
    "R": 156.1875,
    "N": 114.1038,
    "D": 115.0886,
    "C": 103.1388,
    "E": 129.1155,
    "Q": 128.1307,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "L": 113.1594,
    "K": 128.1741,
    "M": 131.1926,
    "F": 147.1766,
    "P": 97.1167,
    "S": 87.0782,
    "T": 101.1051,
    "W": 186.2132,
    "Y": 163.1760,
    "V": 99.1326,
}

ROW15_MD_STATUS = (
    "50.0 ns DONE: 100% pocket <5A, 60.2% Trp<=5A [re-locked 3.61A], "
    "stalk RMSD 1.03A, 0 clashes"
)


@dataclass(frozen=True)
class ThickCorePairSpec:
    mo_idx: int
    tri_idx: int
    mo_external_name: str
    tri_external_name: str
    mo_internal_id: str
    tri_internal_id: str
    head_code: str
    bridge_code: str
    seq_design_code: str
    stalk_code: str
    run_rel: str
    mo_cand_id: str
    tri_cand_id: str
    tri_naming_status: str
    tri_pse_src_name: str
    mo_note_detail: str
    tri_note_detail: str


THICK_CORE_PAIRS: tuple[ThickCorePairSpec, ...] = (
    ThickCorePairSpec(
        mo_idx=17,
        tri_idx=18,
        mo_external_name="MG3Db_S1a_SMP2_CHis_Mo",
        tri_external_name="MG3Db_S1a_SMP2_MCMC6h_CHis_Tri",
        mo_internal_id="arm3_single_s1_bin3_bb08_sol01_bb13_sol02",
        tri_internal_id="arm4_trimer_s1_bin3_bb08_sol01_bb13_sol02_mcmc6h",
        head_code="MG3Db",
        bridge_code="S1a",
        seq_design_code="SMP2",
        stalk_code="MCMC6h",
        run_rel="glyco_binders/runs/mini_gal3_div_75_120/s1_h3_elbow_colab/streamed/rfd4_colab_h3_bin3_bb08_sol01",
        mo_cand_id="s1_bin3_bb08_sol01_bb13_sol02",
        tri_cand_id="s1_bin3_bb08_sol01_bb13_sol02_mcmc6h",
        tri_naming_status="LOCKED | PRIORITY #1 (Thick-Core Trimer)",
        tri_pse_src_name="MG3Db_S1a_SMP2_MCMC6h_CHis_Tri.pse",
        mo_note_detail=(
            "120 aa thick-core diversity bin3 head (108 aa) + S1a elbow (12 aa EEQAELRELDAI); "
            "matched monomer chop of MG3Db_S1a_SMP2_MCMC6h_CHis_Tri (47 aa stalk removed)."
        ),
        tri_note_detail=(
            "Thick-core diversity bin3 S1a MCMC6h trimer winner; 10/10 intact, 3/3 Gal, "
            "gal_ipTM=0.75, 0 cf, 0 bc, 0.143 A splay, 8.98 A stalk COM max."
        ),
    ),
    ThickCorePairSpec(
        mo_idx=19,
        tri_idx=20,
        mo_external_name="MG3H3c_S1b_SMP2_CHis_Mo",
        tri_external_name="MG3H3c_S1b_SMP2_HBNet5h_CHis_Tri",
        mo_internal_id="arm3_single_s1_v2_19_nat_bb09_sol02",
        tri_internal_id="arm4_trimer_s1_v2_19_nat_bb09_sol02_hbnet5h",
        head_code="MG3H3c",
        bridge_code="S1b",
        seq_design_code="SMP2",
        stalk_code="HBNet5h",
        run_rel="glyco_binders/runs/mini_gal3_div_75_120/s1_h3_elbow_colab/streamed/rfd4_colab_h3_v2_19_nat",
        mo_cand_id="s1_v2_19_nat_bb09_sol02",
        tri_cand_id="s1_v2_19_nat_bb09_sol02_hbnet5h",
        tri_naming_status="LOCKED | PRIORITY #1 (Thick-Core Trimer, Asn-locked)",
        tri_pse_src_name="MG3H3c_S1b_SMP2_HBNet5h_CHis_Tri.pse",
        mo_note_detail=(
            "139 aa thick-core 3-helix v2_19_nat head (120 aa) + S1b elbow (19 aa DKEKFEKRKKEYEEKRAKY); "
            "matched monomer chop of MG3H3c_S1b_SMP2_HBNet5h_CHis_Tri (40 aa stalk removed)."
        ),
        tri_note_detail=(
            "Thick-core 3-helix v2_19_nat S1b Asn-locked HBNet5h trimer winner; 3/10 intact, 3/3 Gal, "
            "gal_ipTM=0.607, 0 cf, 0 bc, 0.053 A splay, 9.44 A stalk COM max."
        ),
    ),
    ThickCorePairSpec(
        mo_idx=21,
        tri_idx=22,
        mo_external_name="MG3H3c_S1c_SMP1_CHis_Mo",
        tri_external_name="MG3H3c_S1c_SMP1_MCMC6h_CHis_Tri",
        mo_internal_id="arm3_single_s1_v2_19_nat_bb14_sol01",
        tri_internal_id="arm4_trimer_s1_v2_19_nat_bb14_sol01_mcmc6h",
        head_code="MG3H3c",
        bridge_code="S1c",
        seq_design_code="SMP1",
        stalk_code="MCMC6h",
        run_rel="glyco_binders/runs/mini_gal3_div_75_120/s1_h3_elbow_colab/streamed/rfd4_colab_h3_v2_19_nat",
        mo_cand_id="s1_v2_19_nat_bb14_sol01",
        tri_cand_id="s1_v2_19_nat_bb14_sol01_mcmc6h",
        tri_naming_status="LOCKED | PRIORITY #1 (Thick-Core Trimer)",
        tri_pse_src_name="MG3H3c_S1c_SMP1_MCMC6h_CHis_Tri.pse",
        mo_note_detail=(
            "144 aa thick-core 3-helix v2_19_nat head (120 aa) + S1c elbow (24 aa DEEYYKTEEGKKLLAKREEKRAKR); "
            "matched monomer chop of MG3H3c_S1c_SMP1_MCMC6h_CHis_Tri (47 aa stalk removed)."
        ),
        tri_note_detail=(
            "Thick-core 3-helix v2_19_nat S1c MCMC6h trimer winner; 4/10 intact, 3/3 Gal, "
            "gal_ipTM=0.587, 0 cf, 0 bc, 0.401 A splay, 8.44 A stalk COM max."
        ),
    ),
)


def calc_mw_kda(seq: str) -> float:
    """Compute average protein molecular weight in kDa."""
    return round((sum(AA_WEIGHTS[a] for a in seq) + 18.01524) / 1000.0, 2)


def find_sequons(seq: str) -> list[str]:
    """Return all overlapping N-X-S/T (X != P) sequon matches."""
    return SEQUON_RE.findall(seq)


def check_hygiene(seq_bare: str, seq_his6: str, label: str) -> dict[str, Any]:
    """Assert 0 Cys, 0 de novo Pro (only 1 WT FHFNPRFNE Pro), and 0 sequons bare & tagged."""
    n_cys_bare = seq_bare.count("C")
    n_cys_his6 = seq_his6.count("C")
    if n_cys_bare != 0 or n_cys_his6 != 0:
        raise ValueError(f"{label}: expected 0 Cys, got bare={n_cys_bare}, his6={n_cys_his6}")

    p_indices = [i for i, aa in enumerate(seq_bare) if aa == "P"]
    if len(p_indices) != 1 or "FHFNPRFNE" not in seq_bare:
        raise ValueError(f"{label}: expected exactly 1 native Gal-3C Pro in FHFNPRFNE, got indices={p_indices}")
    p_idx = p_indices[0]
    if seq_bare[max(0, p_idx - 4) : p_idx + 5] != "FHFNPRFNE":
        raise ValueError(f"{label}: Pro at {p_idx} is not native Gal-3C FHFNPRFNE")
    if seq_his6.count("P") != 1:
        raise ValueError(f"{label}: unexpected Pro in His6 tag")

    bare_sequons = find_sequons(seq_bare)
    his6_sequons = find_sequons(seq_his6)
    if bare_sequons or his6_sequons:
        raise ValueError(f"{label}: expected 0 sequons, got bare={bare_sequons}, his6={his6_sequons}")

    return {
        "n_cys": 0,
        "n_pro_native_gal3c": 1,
        "n_denovo_pro": 0,
        "n_sequons_bare": 0,
        "his6_junction_sequons": 0,
    }


def _rewrite_prefix(path_str: str, repo_root: Path) -> Path:
    for prefix in ("<DATA_ROOT>/protein-design", str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])):
        if path_str.startswith(prefix):
            rel = path_str[len(prefix) :].lstrip("/")
            return repo_root / rel
    return Path(path_str)


def extract_and_verify_constructs(
    repo_root: Path = REPO_ROOT,
    pairs: Sequence[ThickCorePairSpec] = THICK_CORE_PAIRS,
) -> list[dict[str, Any]]:
    """Extract verbatim sequences from stage1a_summary.tsv & stage2_summary.tsv and verify chop & hygiene."""
    records: list[dict[str, Any]] = []
    for pair in pairs:
        run_dir = repo_root / pair.run_rel
        s1_rows = {
            r["cand_id"]: r
            for r in csv.DictReader((run_dir / "stage1a_summary.tsv").open("r", encoding="utf-8"), delimiter="\t")
        }
        s2_rows = {
            r["cand_id"]: r
            for r in csv.DictReader((run_dir / "stage2_summary.tsv").open("r", encoding="utf-8"), delimiter="\t")
        }
        if pair.mo_cand_id not in s1_rows:
            raise KeyError(f"Missing {pair.mo_cand_id} in {run_dir / 'stage1a_summary.tsv'}")
        if pair.tri_cand_id not in s2_rows:
            raise KeyError(f"Missing {pair.tri_cand_id} in {run_dir / 'stage2_summary.tsv'}")

        s1 = s1_rows[pair.mo_cand_id]
        s2 = s2_rows[pair.tri_cand_id]
        mo_bare = s1["sequence"].strip().upper()
        tri_bare = s2["sequence"].strip().upper()

        if not tri_bare.startswith(mo_bare):
            raise ValueError(f"{pair.tri_external_name} does not start with exact monomer {pair.mo_external_name}")
        elbow_seq = s1["elbow_seq"].strip().upper()
        if not mo_bare.endswith(elbow_seq):
            raise ValueError(f"{pair.mo_external_name} does not end with elbow_seq {elbow_seq}")
        stalk_suffix = tri_bare[len(mo_bare) :]
        if not stalk_suffix.startswith("GEIAAIK"):
            raise ValueError(f"{pair.tri_external_name} stalk chop mismatch: suffix={stalk_suffix!r}")

        mo_his6 = f"{mo_bare}{HIS6_CTERM_TAG}"
        tri_his6 = f"{tri_bare}{HIS6_CTERM_TAG}"
        mo_hyg = check_hygiene(mo_bare, mo_his6, pair.mo_external_name)
        tri_hyg = check_hygiene(tri_bare, tri_his6, pair.tri_external_name)

        apo_cif_local = _rewrite_prefix(s1["apo_cif"], repo_root)
        apo_json_local = apo_cif_local.parent / (apo_cif_local.stem.removesuffix("_model") + "_data.json")
        holo_cif_raw = _rewrite_prefix(s2["holo_cif"], repo_root)
        # val_af3/<job>/seed-xxx_sample-y/model_relaxed.cif -> <job>_data.json
        holo_json_local = holo_cif_raw.parent.parent / f"{holo_cif_raw.parent.parent.name}_data.json"

        ptm_str = f"{float(s1['ptm']):.2f}"
        plddt_str = f"{float(s1['pLDDT_mean']):.2f}"
        rmsd_str = f"{float(s1['core_29_ca_rmsd_A']):.3f}"
        mo_af3_metrics = f"apo pTM={ptm_str}, pLDDT={plddt_str}, core_RMSD={rmsd_str} A"

        gal_iptm = f"{float(s2['holo_gal_iptm']):.3f}"
        splay = f"{float(s2['holo_tip_splay_A']):.3f}"
        com_max = f"{float(s2['holo_stalk_com_dist_max_A']):.3f}"
        tri_af3_metrics = (
            f"{int(s2['holo_n_intact'])}/{int(s2['holo_n_samples'])} intact, "
            f"{int(s2['holo_n_gal'])}/3 Gal, gal_ipTM={gal_iptm}, "
            f"splay={splay} A, COM_max={com_max} A, clashes={int(s2['holo_bare_clash'])}"
        )

        # Conserved Gal-3C pocket Trp in NNWGR motif
        w_match = re.search(r"NNWGR", mo_bare)
        pocket_trp_resi = (w_match.start() + 3) if w_match else None

        records.append(
            {
                "order_index": pair.mo_idx,
                "external_name": pair.mo_external_name,
                "internal_id": pair.mo_internal_id,
                "arm": "Arm 3",
                "arm_label": "Single Mini-Gal-3C Monomer",
                "priority": "Arm 3 (Matched Monomer)",
                "head_code": pair.head_code,
                "bridge_code": pair.bridge_code,
                "seq_design_code": pair.seq_design_code,
                "stalk_code": "-",
                "his_tag_code": "CHis",
                "oligomer_code": "Mo",
                "matched_pair_external": pair.tri_external_name,
                "naming_status": "LOCKED | Arm 3 (Matched Monomer)",
                "source_cand_id": pair.mo_cand_id,
                "seq_len_aa": len(mo_bare),
                "ordered_len_aa": len(mo_his6),
                "mw_bare_kda": calc_mw_kda(mo_bare),
                "mw_ordered_kda": calc_mw_kda(mo_his6),
                "free_terminus": "C-term",
                "tag_scheme": "C-term GSHHHHHH",
                **mo_hyg,
                "matched_parent_id": pair.tri_internal_id,
                "monomer_trimer_match": f"EXACT_PREFIX_OF:{pair.tri_internal_id}",
                "af3_metrics": mo_af3_metrics,
                "md_status": "N/A (monomer/control)",
                "source_json": str(apo_json_local),
                "apo_cif_rel": str(apo_cif_local.relative_to(repo_root)),
                "pse_folders": str(PANEL_DIR_DEFAULT / "testables_pse_and_md"),
                "pse_filename": f"{pair.mo_idx:02d}_{pair.mo_external_name}.pse",
                "pocket_trp_resi": pocket_trp_resi,
                "sequence_bare": mo_bare,
                "his6_construct_id": f"{pair.mo_internal_id}_His6",
                "sequence_his6": mo_his6,
                "notes": pair.mo_note_detail,
                "stalk_suffix": stalk_suffix,
            }
        )
        records.append(
            {
                "order_index": pair.tri_idx,
                "external_name": pair.tri_external_name,
                "internal_id": pair.tri_internal_id,
                "arm": "Arm 4",
                "arm_label": "PRIORITY #1 — Trimer Mini-Gal-3C Winner",
                "priority": "PRIORITY #1",
                "head_code": pair.head_code,
                "bridge_code": pair.bridge_code,
                "seq_design_code": pair.seq_design_code,
                "stalk_code": pair.stalk_code,
                "his_tag_code": "CHis",
                "oligomer_code": "Tri",
                "matched_pair_external": pair.mo_external_name,
                "naming_status": pair.tri_naming_status,
                "source_cand_id": pair.tri_cand_id,
                "seq_len_aa": len(tri_bare),
                "ordered_len_aa": len(tri_his6),
                "mw_bare_kda": calc_mw_kda(tri_bare),
                "mw_ordered_kda": calc_mw_kda(tri_his6),
                "free_terminus": "C-term",
                "tag_scheme": "C-term GSHHHHHH",
                **tri_hyg,
                "matched_parent_id": pair.mo_internal_id,
                "monomer_trimer_match": f"CONTAINS_EXACT_PREFIX:{pair.mo_internal_id}",
                "af3_metrics": tri_af3_metrics,
                "md_status": "AF3-validated thick-core trimer winner",
                "source_json": str(holo_json_local),
                "tri_pse_src_name": pair.tri_pse_src_name,
                "pse_folders": str(THICK_CORE_PSE_DIR_DEFAULT),
                "pse_filename": f"{pair.tri_idx:02d}_{pair.tri_external_name}.pse",
                "sequence_bare": tri_bare,
                "his6_construct_id": f"{pair.tri_internal_id}_His6",
                "sequence_his6": tri_his6,
                "notes": pair.tri_note_detail,
            }
        )
    return records


def _min_dist_between_selections(cmd: Any, sel_a: str, sel_b: str) -> float:
    pts_a = np.asarray(cmd.get_coords(sel_a, 1), dtype=np.float64)
    pts_b = np.asarray(cmd.get_coords(sel_b, 1), dtype=np.float64)
    if pts_a is None or pts_b is None or len(pts_a) == 0 or len(pts_b) == 0:
        return 99.9
    d = pts_a[:, None, :] - pts_b[None, :, :]
    return float(np.sqrt(np.min(np.sum(d * d, axis=-1))))


def _minimize_cterm_tag_clashes(
    cmd: Any,
    *,
    obj_name: str,
    chain: str,
    bare_len: int,
    clash_cutoff_A: float = 2.4,
) -> float:
    tag_sel = f"{obj_name} and chain {chain} and resi {bare_len + 1}-{bare_len + 8} and not hydrogens"
    env_sel = (
        f"{obj_name} and not ({obj_name} and chain {chain} and resi {bare_len}-{bare_len + 8}) "
        f"and not hydrogens"
    )
    d0 = _min_dist_between_selections(cmd, tag_sel, env_sel)
    if d0 >= clash_cutoff_A:
        return round(d0, 3)

    a1 = f"{obj_name} and chain {chain} and resi {bare_len} and name N"
    a2 = f"{obj_name} and chain {chain} and resi {bare_len} and name CA"
    a3 = f"{obj_name} and chain {chain} and resi {bare_len} and name C"
    a4 = f"{obj_name} and chain {chain} and resi {bare_len + 1} and name N"
    best_d = d0
    try:
        orig_angle = float(cmd.get_dihedral(a1, a2, a3, a4))
    except Exception:
        return round(d0, 3)

    best_angle = orig_angle
    for step in range(1, 12):
        cand_angle = orig_angle + step * 30.0
        cmd.set_dihedral(a1, a2, a3, a4, cand_angle)
        d = _min_dist_between_selections(cmd, tag_sel, env_sel)
        if d > best_d:
            best_d = d
            best_angle = cand_angle
    cmd.set_dihedral(a1, a2, a3, a4, best_angle)
    return round(best_d, 3)


def render_apo_monomer_his6_pse(
    spec: Mapping[str, Any],
    out_pse: Path,
    *,
    cmd_mod: Any = None,
    editor_mod: Any = None,
) -> dict[str, Any]:
    """Render one Stage-1A Apo 1x monomer AF3 CIF with bright-magenta C-term GSHHHHHH."""
    if cmd_mod is None or editor_mod is None:
        import pymol  # noqa: PLC0415

        pymol.finish_launching(["pymol", "-cq"])
        from pymol import cmd as _cmd, editor as _editor  # noqa: PLC0415

        cmd = _cmd
        editor = _editor
    else:
        cmd = cmd_mod
        editor = editor_mod

    cif_path = Path(spec["cif_path"])
    if not cif_path.exists():
        raise FileNotFoundError(f"Missing Apo 1x CIF: {cif_path}")

    bare_len = int(spec["seq_len_aa"])
    expected_seq = str(spec["sequence_his6"])
    pocket_trp_resi = spec.get("pocket_trp_resi")

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("antialias", 1)
    cmd.set("depth_cue", 0)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("stick_radius", 0.18)
    cmd.set("static_singletons", 1)

    cmd.load(str(cif_path), "complex")
    cmd.remove(f"complex and chain A and resi {bare_len + 1}-9999")
    cmd.remove("complex and chain A and name OXT")
    cmd.valence(
        2,
        f"complex and chain A and resi {bare_len} and name C",
        f"complex and chain A and resi {bare_len} and name O",
    )
    cmd.select("pk1", f"complex and chain A and resi {bare_len} and name C")
    for aa in HIS6_CTERM_TAG:
        editor.attach_amino_acid("pk1", AA_FRAGMENT_MAP[aa], ss=4, hydro=0)

    cmd.remove("complex and hydro")
    cmd.sort("complex")
    cmd.dss("complex")

    min_tag_dist = _minimize_cterm_tag_clashes(cmd, obj_name="complex", chain="A", bare_len=bare_len)

    cmd.hide("everything", "all")
    cmd.select("binder", f"complex and chain A and resi 1-{bare_len}")
    cmd.select("his6_tag", f"complex and chain A and resi {bare_len + 1}-{bare_len + 8}")
    cmd.show("cartoon", "binder")
    cmd.color("marine", "binder")

    if pocket_trp_resi is not None:
        cmd.select("gal_pocket_trp", f"complex and chain A and resi {int(pocket_trp_resi)}")
        if cmd.count_atoms("gal_pocket_trp") > 0:
            cmd.show("sticks", "gal_pocket_trp and not name N+C+O")
            cmd.color("yellow", "gal_pocket_trp and elem C")
            cmd.util.cnc("gal_pocket_trp")

    cmd.show("cartoon", "his6_tag")
    cmd.show("sticks", "his6_tag and not hydrogens")
    cmd.color("magenta", "his6_tag")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 4.0)

    out_pse.parent.mkdir(parents=True, exist_ok=True)
    cmd.save(str(out_pse))

    cmd.reinitialize()
    cmd.load(str(out_pse))
    fa = cmd.get_fastastr("complex and chain A")
    seq = "".join(fa.splitlines()[1:]).strip()
    if seq != expected_seq:
        raise RuntimeError(
            f"{out_pse.name} chain A mismatch: got len={len(seq)}, expected len={len(expected_seq)}"
        )
    his_atoms = int(cmd.count_atoms("his6_tag"))
    if his_atoms != 70:
        raise RuntimeError(f"{out_pse.name} his6_tag atom count={his_atoms}, expected 70")

    size_bytes = int(out_pse.stat().st_size)
    if size_bytes <= 0:
        raise RuntimeError(f"{out_pse.name} is empty")

    return {
        "order_index": int(spec["order_index"]),
        "external_name": spec["external_name"],
        "pse_path": str(out_pse),
        "size_bytes": size_bytes,
        "seq_len": len(seq),
        "his6_tag_atoms": his_atoms,
        "min_tag_dist_A": min_tag_dist,
    }


def build_monomer_pses_on_work(
    mo_records: Sequence[Mapping[str, Any]],
    *,
    panel_dir: Path = PANEL_DIR_DEFAULT,
    repo_root: Path = REPO_ROOT,
    work_host: str = "work",
    work_repo: str = WORK_REPO,
    pymol_python: Path = DEFAULT_PYMOL_PYTHON,
) -> list[dict[str, Any]]:
    """Build the 3 matched Apo 1x monomer His6 `.pse`s on `work` and pull them back."""
    pse_dir = panel_dir / "testables_pse_and_md"
    pse_dir.mkdir(parents=True, exist_ok=True)
    rel_pse_dir = pse_dir.relative_to(repo_root)
    work_pse_dir = f"{work_repo}/{rel_pse_dir}"
    work_scripts_dir = f"{work_repo}/glyco_binders/scripts"

    specs_for_work = []
    for rec in mo_records:
        specs_for_work.append(
            {
                "order_index": rec["order_index"],
                "external_name": rec["external_name"],
                "seq_len_aa": rec["seq_len_aa"],
                "sequence_his6": rec["sequence_his6"],
                "pocket_trp_resi": rec["pocket_trp_resi"],
                "cif_path": f"{work_repo}/{rec['apo_cif_rel']}",
                "out_pse": f"{work_pse_dir}/{rec['pse_filename']}",
            }
        )

    subprocess.run(
        ["rsync", "-az", str(Path(__file__).resolve()), f"{work_host}:{work_scripts_dir}/"],
        check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", work_host, f"mkdir -p {shlex.quote(work_pse_dir)}"],
        check=True,
    )

    spec_json = json.dumps(specs_for_work)
    remote_py = (
        f"cd {shlex.quote(work_repo)} && {shlex.quote(str(pymol_python))} - << 'EOF'\n"
        "import json, pathlib, sys\n"
        f"sys.path.insert(0, {work_scripts_dir!r})\n"
        "import append_thick_core_panel as mod\n"
        f"specs = json.loads({spec_json!r})\n"
        "out = []\n"
        "for sp in specs:\n"
        "    res = mod.render_apo_monomer_his6_pse(sp, pathlib.Path(sp['out_pse']))\n"
        "    out.append(res)\n"
        "print(json.dumps(out))\n"
        "EOF"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", work_host, remote_py],
        text=True,
        capture_output=True,
        check=True,
    )
    results = json.loads(proc.stdout.strip().splitlines()[-1])

    for rec in mo_records:
        fn = rec["pse_filename"]
        subprocess.run(
            ["rsync", "-az", f"{work_host}:{work_pse_dir}/{fn}", str(pse_dir / fn)],
            check=True,
        )
    return results


def _read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def _write_tsv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def _upsert_rows(
    existing: list[dict[str, str]],
    key_col: str,
    new_rows: Sequence[Mapping[str, Any]],
    sort_col: str,
) -> list[dict[str, str]]:
    by_key: dict[str, dict[str, str]] = {str(r[key_col]): dict(r) for r in existing}
    for nr in new_rows:
        str_row = {k: str(v) for k, v in nr.items()}
        by_key[str_row[key_col]] = str_row
    out = list(by_key.values())
    out.sort(key=lambda r: int(r[sort_col]))
    return out


def _parse_fasta_ordered(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    hdr = ""
    seq: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if hdr:
                records.append((hdr, "".join(seq)))
            hdr = line
            seq = []
        elif line.strip():
            seq.append(line.strip())
    if hdr:
        records.append((hdr, "".join(seq)))
    return records


def _upsert_fasta(path: Path, new_entries: Sequence[tuple[str, str]]) -> None:
    existing = _parse_fasta_ordered(path)
    ordered_ids: list[str] = []
    by_id: dict[str, tuple[str, str]] = {}
    for hdr, seq in existing:
        rec_id = hdr[1:].split()[0]
        if rec_id not in by_id:
            ordered_ids.append(rec_id)
        by_id[rec_id] = (hdr, seq)
    for hdr, seq in new_entries:
        rec_id = hdr[1:].split()[0]
        if rec_id not in by_id:
            ordered_ids.append(rec_id)
        by_id[rec_id] = (hdr, seq)
    lines: list[str] = []
    for rec_id in ordered_ids:
        hdr, seq = by_id[rec_id]
        lines.append(hdr)
        lines.append(seq)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_to_panel_files(
    records: Sequence[Mapping[str, Any]],
    *,
    panel_dir: Path = PANEL_DIR_DEFAULT,
    thick_core_pse_dir: Path = THICK_CORE_PSE_DIR_DEFAULT,
    copy_trimer_pses: bool = True,
) -> dict[str, Any]:
    """Update all 5 panel files, copy 3 trimer PSEs, and update testables_pse_and_md/README.md."""
    naming_path = panel_dir / "NAMING_MAP.tsv"
    tsv_path = panel_dir / "wetlab_testable_panel_2026-12-02.tsv"
    ext_fasta_path = panel_dir / "wetlab_testable_panel_EXTERNAL_NAMES_2026-12-02.fasta"
    int_fasta_path = panel_dir / "wetlab_testable_panel_2026-12-02.fasta"
    summary_md_path = panel_dir / "WETLAB_ORDERING_SUMMARY_2026-12-02.md"
    pse_dir = panel_dir / "testables_pse_and_md"
    pse_readme_path = pse_dir / "README.md"

    # 1. Copy the 3 trimer PSEs into testables_pse_and_md/
    if copy_trimer_pses:
        for rec in records:
            if rec["oligomer_code"] == "Tri":
                src = thick_core_pse_dir / rec["tri_pse_src_name"]
                if not src.exists():
                    raise FileNotFoundError(f"Missing trimer PSE source: {src}")
                dst = pse_dir / rec["pse_filename"]
                shutil.copy2(src, dst)

    # 2. Update NAMING_MAP.tsv (plus row #15 status)
    nm_fields, nm_rows = _read_tsv(naming_path)
    for r in nm_rows:
        if r["panel_idx"] == "15":
            r["status"] = "LOCKED | PRIORITY #1 (50.0 ns MD PROVEN)"
    nm_new = [
        {
            "panel_idx": f"{rec['order_index']:02d}",
            "external_name": rec["external_name"],
            "internal_id": rec["internal_id"],
            "arm": rec["arm"],
            "head_code": rec["head_code"],
            "bridge_code": rec["bridge_code"],
            "seq_design_code": rec["seq_design_code"],
            "stalk_code": rec["stalk_code"],
            "his_tag_code": rec["his_tag_code"],
            "oligomer_code": rec["oligomer_code"],
            "matched_pair_external": rec["matched_pair_external"],
            "status": rec["naming_status"],
        }
        for rec in records
    ]
    nm_merged = _upsert_rows(nm_rows, "panel_idx", nm_new, "panel_idx")
    _write_tsv(naming_path, nm_fields, nm_merged)

    # 3. Update wetlab_testable_panel_2026-12-02.tsv (plus row #15 MD status)
    tsv_fields, tsv_rows = _read_tsv(tsv_path)
    for r in tsv_rows:
        if int(r["order_index"]) == 15:
            r["md_status"] = ROW15_MD_STATUS
            r["notes"] = (
                "S2 Circular Permutation #1 (AF3 JSON verified length = 129 aa); "
                "7/10 intact, 3/3 Gal, 0 clashes, 0.004 A splay, 9.96 A COM, gal_iptm=0.583; "
                f"{ROW15_MD_STATUS}."
            )
    tsv_new = [{k: rec.get(k, "") for k in tsv_fields} for rec in records]
    tsv_merged = _upsert_rows(tsv_rows, "order_index", tsv_new, "order_index")
    _write_tsv(tsv_path, tsv_fields, tsv_merged)

    # 4. Update EXTERNAL_NAMES FASTA (22 His-tagged entries)
    ext_entries = [
        (
            f">{rec['external_name']} | {rec['ordered_len_aa']} aa | {rec['mw_ordered_kda']} kDa | "
            f"{rec['tag_scheme']} | {rec['arm']} ({rec['arm_label']}) | "
            f"matched_pair={rec['matched_pair_external']} | cys=0 | denovo_pro=0 | sequons=0",
            rec["sequence_his6"],
        )
        for rec in records
    ]
    _upsert_fasta(ext_fasta_path, ext_entries)

    # 5. Update internal reference FASTA (44 entries: bare + His6)
    int_entries: list[tuple[str, str]] = []
    for rec in records:
        int_entries.append(
            (
                f">{rec['internal_id']} | {rec['arm']} | len={rec['seq_len_aa']}aa | "
                f"free_term={rec['free_terminus']} | tag={rec['tag_scheme']} | "
                f"cys=0 | denovo_pro=0 | sequons=0",
                rec["sequence_bare"],
            )
        )
        int_entries.append(
            (
                f">{rec['his6_construct_id']} | {rec['arm']} | len={rec['ordered_len_aa']}aa | "
                f"tag=C-term_GSHHHHHH | cys=0 | denovo_pro=0 | his6_junction_sequons=0",
                rec["sequence_his6"],
            )
        )
    _upsert_fasta(int_fasta_path, int_entries)

    # 6. Write WETLAB_ORDERING_SUMMARY_2026-12-02.md (cleanly updated 16 -> 22)
    _write_ordering_summary_md(summary_md_path, tsv_merged)

    # 7. Write testables_pse_and_md/README.md (22 PSEs + 3 MD trajectory folders)
    _write_pse_readme_md(pse_readme_path, nm_merged)

    return {
        "n_rows_naming_map": len(nm_merged),
        "n_rows_tsv": len(tsv_merged),
        "n_ext_fasta": len(_parse_fasta_ordered(ext_fasta_path)),
        "n_int_fasta": len(_parse_fasta_ordered(int_fasta_path)),
    }


def _write_ordering_summary_md(path: Path, tsv_rows: Sequence[Mapping[str, str]]) -> None:
    lines = [
        "# 4-Arm Wet-Lab Testable Ordering Package (2026-12-02)",
        "",
        "Prepared for *E. coli* cytoplasmic expression (`0` cysteines, `0` de novo prolines, `0` internal N-glycosylation sequons in every construct; all sequences extracted verbatim from verified AlphaFold 3 / MD JSONs on disk).",
        "",
        "## Locked External Naming Grammar & Legend",
        "",
        f"All {len(tsv_rows)} constructs use the PI-approved external naming grammar (full mapping in [NAMING_MAP.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/NAMING_MAP.tsv)):",
        "",
        "```text",
        "<Head>_[<Bridge>_][<SeqDesign>_][<Stalk>_]<NHis|CHis>_<Mo|Tri>",
        "```",
        "",
        "| Token Group | Code | Meaning |",
        "|---|---|---|",
        "| **Head** | `Gal3WT` | Native human Gal-3C (`C173S`, `138 aa`) |",
        "| | `MG3` | Mini-Gal-3C core head (`80–93 aa`, standard or circularly permuted) |",
        "| | `MG3H3a` / `MG3H3b` / `MG3H3c` | Standalone / thick-core 3-helix Mini-Gal3 v2 heads (`118` / `123` / `120 aa`) |",
        "| | `MG3Da` / `MG3Db` | Standalone / thick-core diversity-bin Mini-Gal-3C heads (`97` / `108 aa`) |",
        "| **Bridge** | `Rib` | Ribbons/loop-rich connector (`Arm 2` WT Gal-3C PoC) |",
        "| | `HL7` | 7-aa helical linker (`EAAAKGS`) |",
        "| | `S1a` / `S1b` / `S1c` | Strategy 1 elbow-extended head bridges |",
        "| | `S2a` / `S2b` | Strategy 2 circularly permuted turn-cap bridges |",
        "| **SeqDesign** | `LMP1` | LigandMPNN design #1 |",
        "| | `SMP1` / `SMP2` | SolubleMPNN solution #1 / #2 |",
        "| **Stalk** | `WLT4h` / `WLT7h` | `4`-heptad / `7`-heptad coiled-coil trimer stalk |",
        "| | `MCMC6h` | MCMC-refined `6`-heptad coiled-coil trimer stalk |",
        "| | `HBNet5h` | HBNet `5`-heptad coiled-coil trimer stalk |",
        "| **His Tag** | `NHis` / `CHis` | N-term `MHHHHHHGS` / C-term `GSHHHHHH` |",
        "| **Oligomer** | `Mo` / `Tri` | Monomer (`1x`) / Coiled-coil Trimer (`3x`) |",
        "",
        "## How the 4 Arms Work Together",
        "",
        "- **Arm 1 — Positive Control (`1` construct):** `Gal3WT_CHis_Mo` (`138 aa` bare / `146 aa` ordered, C-terminal `GSHHHHHH`). Confirms baseline monomeric galactose binding.",
        "- **Arm 2 — Multivalent Proof-of-Concept (`1` construct):** `Gal3WT_Rib_SMP2_HBNet5h_NHis_Tri` (`215 aa` bare / `224 aa` ordered). **Important cloning & expression note:** its free terminus is the **N-terminus** (the Gal-3C head sits at the C-terminus), so drop N-SUMO and order it with a direct N-terminal **`MHHHHHHGS`** tag (avoiding `MGSSHHHHHH` to prevent `+178 Da` gluconoylation in BL21 and eliminating Ulp1 cleavage / reverse-IMAC; do **not** append a C-terminal His6 tag). For its exposed internal `KKR` / `GGVVDKDK` rib junction, **express in BL21(DE3) at 18 °C and lyse on ice with EDTA-free protease inhibitor cocktail + 1 mM PMSF**.",
        "- **Arm 3 — Single Mini-Gal-3C Monomers (`12` constructs):** Matched monomeric heads (with trimer helical bundles removed: `MG3_LMP1_CHis_Mo`, `MG3_S1a_SMP1_CHis_Mo`, `MG3_S1b_SMP2_CHis_Mo`, `MG3_S2a_SMP2_CHis_Mo`, `MG3_S2b_SMP2_CHis_Mo`, plus the 3 new thick-core matched monomer chops `MG3Db_S1a_SMP2_CHis_Mo`, `MG3H3c_S1b_SMP2_CHis_Mo`, `MG3H3c_S1c_SMP1_CHis_Mo`) and standalone 3-helix (`MG3H3a_SMP1_CHis_Mo`, `MG3H3b_SMP1_CHis_Mo`) and diversity (`MG3Da_SMP2_CHis_Mo`, `MG3Db_SMP1_CHis_Mo`) monomers, all with C-terminal `GSHHHHHH` tags. These serve as the direct 1x baseline for Arm 4 avidity.",
        "- **Arm 4 — PRIORITY #1 Trimer Mini-Gal-3C Winners (`8` constructs):** Flagship de novo trimeric Mini-Gal-3C candidates with helical coiled-coil stalks pointing away from the sugar (`C-term GSHHHHHH`), including three `40–50 ns` MD-proven leads (`MG3_LMP1_HL7_WLT4h_CHis_Tri` at `50 ns`, `MG3_S1a_SMP1_WLT7h_CHis_Tri` at `40 ns`, `MG3_S2a_SMP2_HBNet5h_CHis_Tri` at `50 ns`), `MG3_S1b_SMP2_MCMC6h_CHis_Tri`, `MG3_S2b_SMP2_WLT4h_CHis_Tri`, and the 3 new thick-core trimer winners (`MG3Db_S1a_SMP2_MCMC6h_CHis_Tri`, `MG3H3c_S1b_SMP2_HBNet5h_CHis_Tri`, `MG3H3c_S1c_SMP1_MCMC6h_CHis_Tri`).",
        "",
        f"## Construct Ordering Table ({len(tsv_rows)} Constructs)",
        "",
        "| # | Arm | External Name | Internal ID | Length (Bare / Ordered) | Tagging | Hygiene (Cys / De Novo Pro / Bare Sequon) | Key Validation | `.pse` File |",
        "|---:|---|---|---|---:|---|---|---|---|",
    ]

    for row in tsv_rows:
        idx = int(row["order_index"])
        ext = row["external_name"]
        iid = row["internal_id"]
        arm = row["arm"]
        lb = row["seq_len_aa"]
        lo = row["ordered_len_aa"]
        tag = row["tag_scheme"]
        jxn = row["his6_junction_sequons"]
        hyg = f"{row['n_cys']} / {row['n_denovo_pro']} / {row['n_sequons_bare']}"
        if jxn and jxn != "0":
            hyg += f" (His6 jxn: {jxn})"
        val = row["af3_metrics"]
        if row["md_status"] and not row["md_status"].startswith("N/A") and row["md_status"] not in val:
            if row["md_status"] not in ("AF3-validated trimer lead", "AF3-validated thick-core trimer winner"):
                val += f"; {row['md_status']}"
        pse_fn = f"{idx:02d}_{ext}.pse"
        pse_link = f"[{pse_fn}](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/{pse_fn})"
        lines.append(
            f"| {idx:02d} | {arm} | `{ext}` | `{iid}` | {lb} / {lo} aa | {tag} | {hyg} | {val} | {pse_link} |"
        )

    lines.extend(
        [
            "",
            "## Clickable `<CONTROL_HOST>` `.pse` Structure & MD Folders",
            "",
            f"- **Unified Tester-Facing `.pse` & MD Directory:** [testables_pse_and_md](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md) (`{len(tsv_rows)}` renamed `.pse` files + `3` MD trajectory folders)",
            "  - `50 ns` MD trajectory: [MG3_LMP1_HL7_WLT4h_CHis_Tri_50ns](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/md_trajectories/MG3_LMP1_HL7_WLT4h_CHis_Tri_50ns)",
            "  - `40 ns` MD trajectory: [MG3_S1a_SMP1_WLT7h_CHis_Tri_40ns](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/md_trajectories/MG3_S1a_SMP1_WLT7h_CHis_Tri_40ns)",
            "  - `50 ns` MD trajectory: [MG3_S2a_SMP2_HBNet5h_CHis_Tri_50ns](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/md_trajectories/MG3_S2a_SMP2_HBNet5h_CHis_Tri_50ns)",
            "- **Original Source Run `.pse` Folders (Internal Reference):**",
            "  - [linker_sweetspot_pses_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/linker_sweetspot_pses_2026-12-01)",
            "  - [wt_gal3c_s1_trimer_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/wt_gal3c_s1_trimer_2026-12-01)",
            "  - [md_completed_50ns_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/md_completed_50ns_2026-12-01)",
            "  - [stage2_6h7h_af3_trimers_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/stage2_6h7h_af3_trimers_2026-12-01)",
            "  - [stage2_af3_trimers_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/stage2_af3_trimers_2026-12-01)",
            "  - [stage2_s2_cp_af3_trimers_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/stage2_s2_cp_af3_trimers_2026-12-01)",
            "  - [fixed_head_rfd4_backbones_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/fixed_head_rfd4_backbones_2026-12-01)",
            "  - [mg3v2_3helix_stage1b_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/mg3v2_3helix_stage1b_2026-12-01)",
            "  - [mg3_div_75_120_stage1b_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/mg3_div_75_120_stage1b_2026-12-01)",
            "  - [thick_core_trimers_2026-12-02](file://<DATA_ROOT>/protein-design/factorC-binder/results/thick_core_trimers_2026-12-02)",
            "  - [md_completed_2026-12-02](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/md_completed_2026-12-02)",
            "  - [md_running_structures_2026-12-01](file://<DATA_ROOT>/protein-design/factorC-binder/glyco_binders/results/md_running_structures_2026-12-01)",
            "",
            "## Practical Wet-Lab & Sequence Notes",
            "",
            "1. **Verified AF3 Lengths for Strategy 2 Circular Permutants:** Extracting directly from the verified AF3 JSONs on disk confirms `MG3_S2a_SMP2_CHis_Mo` (`arm3_single_s2_cp_bb02_sol02`) is `89 aa` (`129 aa` trimer `MG3_S2a_SMP2_HBNet5h_CHis_Tri`) and `MG3_S2b_SMP2_CHis_Mo` (`arm3_single_s2_cp_bb11_sol02`) is `91 aa` (`121 aa` trimer `MG3_S2b_SMP2_WLT4h_CHis_Tri`).",
            "2. **Arm 2 Tag Orientation & Protease Defense:** `Gal3WT_Rib_SMP2_HBNet5h_NHis_Tri` places the `HBNet5h + Rib` trimerization stalk at the N-terminus and native `Gal-3C` at the C-terminus, so we drop N-SUMO and emit **`MHHHHHHGS` + bare ORF** (`224 aa`, `0 Cys`, `0` new sequons; avoids `MGSSHHHHHH` `+178 Da` gluconoylation in BL21 and eliminates Ulp1 cleavage / reverse-IMAC). For the exposed internal `KKR` / `GGVVDKDK` rib junction, **express in BL21(DE3) at 18 °C and lyse on ice with EDTA-free protease inhibitor cocktail + 1 mM PMSF**.",
            "3. **C-terminal Junction Note (`MG3_S2b_SMP2_CHis_Mo`):** The bare sequence ends with `...GRRDEN` (`0` sequons). Appending `GSHHHHHH` forms `NGS` at the C-terminal tag junction; this is inert in *E. coli* cytoplasmic expression (no N-glycosylation machinery), or can be avoided by using `GSGHHHHHH` if ever moved to mammalian cells.",
            "4. **Thick-Core Matched Monomer Chops (`17, 19, 21`):** Each monomer preserves the exact head + Strategy-1 elbow (`120 aa`, `139 aa`, `144 aa`) cleanly before the `GEIAAIK...` coiled-coil stalk, verified `100%` prefix-matched to its paired Arm 4 trimer (`18, 20, 22`).",
            "5. **Package Files:**",
            "   - Naming map: [NAMING_MAP.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/NAMING_MAP.tsv)",
            f"   - Tester-facing external-only FASTA ({len(tsv_rows)} His-tagged constructs): [wetlab_testable_panel_EXTERNAL_NAMES_2026-12-02.fasta](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/wetlab_testable_panel_EXTERNAL_NAMES_2026-12-02.fasta)",
            "   - Master TSV table (`external_name` first, `internal_id` preserved): [wetlab_testable_panel_2026-12-02.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/wetlab_testable_panel_2026-12-02.tsv)",
            f"   - Internal reference FASTA ({2 * len(tsv_rows)} entries: bare + His6): [wetlab_testable_panel_2026-12-02.fasta](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/wetlab_testable_panel_2026-12-02.fasta)",
            "   - PyMOL `.pse` & MD directory: [testables_pse_and_md](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md)",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_pse_readme_md(path: Path, nm_rows: Sequence[Mapping[str, str]]) -> None:
    lines = [
        "# Wet-Lab Testable Panel Structures & MD Trajectories (Locked External Names)",
        "",
        f"All `{len(nm_rows)}` PyMOL sessions (`.pse`) and `3` explicit-solvent MD trajectory packages use the PI-approved external naming convention (`<Head>_[<Bridge>_][<SeqDesign>_][<Stalk>_]<NHis|CHis>_<Mo|Tri>`).",
        "",
        f"## PyMOL Sessions (`{len(nm_rows)}` Constructs)",
        "",
        "| # | Arm | External Name | PyMOL File | Matched Pair |",
        "|---:|---|---|---|---|",
    ]
    for r in nm_rows:
        idx = int(r["panel_idx"])
        ext = r["external_name"]
        fn = f"{idx:02d}_{ext}.pse"
        lines.append(
            f"| {idx:02d} | {r['arm']} | `{ext}` | [{fn}](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/{fn}) | `{r['matched_pair_external']}` |"
        )

    lines.extend(
        [
            "",
            "## Explicit-Solvent MD Trajectories (`md_trajectories/`)",
            "",
            "- **`MG3_LMP1_HL7_WLT4h_CHis_Tri_50ns/`** ([folder](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/md_trajectories/MG3_LMP1_HL7_WLT4h_CHis_Tri_50ns)): `50 ns` explicit-solvent MD on `A3G3F` (`3/3` Gal `97.7%` over `0–50 ns`, `100.0%` over `40–50 ns`; includes aligned `100`-frame PDB, final/movie `.pse`, and compressed full trajectory).",
            "- **`MG3_S1a_SMP1_WLT7h_CHis_Tri_40ns/`** ([folder](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/md_trajectories/MG3_S1a_SMP1_WLT7h_CHis_Tri_40ns)): `40 ns` explicit-solvent MD on `A3G3F` (`3/3` Gal `99.60%` Trp `<= 5.0 Å`, `100.0%` pocket `< 5.0 Å`; includes aligned `76`-frame PDB, final/movie `.pse`, and compressed full trajectory).",
            "- **`MG3_S2a_SMP2_HBNet5h_CHis_Tri_50ns/`** ([folder](file://<DATA_ROOT>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/testables_pse_and_md/md_trajectories/MG3_S2a_SMP2_HBNet5h_CHis_Tri_50ns)): `50.0 ns` explicit-solvent MD on `A3G3F` (`100%` pocket `< 5 Å`, `60.2%` Trp `<= 5 Å` [re-locked `3.61 Å`], stalk RMSD `1.03 Å`, `0` clashes; includes aligned `101`-frame PDB, final/movie `.pse`, and preview PNG).",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_panel_outputs(panel_dir: Path = PANEL_DIR_DEFAULT, expected_count: int = 22) -> dict[str, Any]:
    """Verify 22/22 FASTA-to-TSV His-tagged sequence identity and 22/22 non-empty .pse files."""
    tsv_path = panel_dir / "wetlab_testable_panel_2026-12-02.tsv"
    ext_fasta_path = panel_dir / "wetlab_testable_panel_EXTERNAL_NAMES_2026-12-02.fasta"
    int_fasta_path = panel_dir / "wetlab_testable_panel_2026-12-02.fasta"
    naming_path = panel_dir / "NAMING_MAP.tsv"
    pse_dir = panel_dir / "testables_pse_and_md"

    _, tsv_rows = _read_tsv(tsv_path)
    _, nm_rows = _read_tsv(naming_path)
    ext_recs = _parse_fasta_ordered(ext_fasta_path)
    int_recs = _parse_fasta_ordered(int_fasta_path)

    if len(tsv_rows) != expected_count:
        raise AssertionError(f"Expected {expected_count} TSV rows, got {len(tsv_rows)}")
    if len(nm_rows) != expected_count:
        raise AssertionError(f"Expected {expected_count} NAMING_MAP rows, got {len(nm_rows)}")
    if len(ext_recs) != expected_count:
        raise AssertionError(f"Expected {expected_count} external FASTA records, got {len(ext_recs)}")
    if len(int_recs) != 2 * expected_count:
        raise AssertionError(f"Expected {2 * expected_count} internal FASTA records, got {len(int_recs)}")

    ext_map = {hdr[1:].split()[0]: seq for hdr, seq in ext_recs}
    int_map = {hdr[1:].split()[0]: seq for hdr, seq in int_recs}
    pse_sizes: dict[str, int] = {}

    for row in tsv_rows:
        idx = int(row["order_index"])
        ext = row["external_name"]
        iid = row["internal_id"]
        his_id = row["his6_construct_id"]
        seq_bare = row["sequence_bare"]
        seq_his6 = row["sequence_his6"]

        if ext_map.get(ext) != seq_his6:
            raise AssertionError(f"External FASTA mismatch for #{idx:02d} {ext}")
        if int_map.get(iid) != seq_bare:
            raise AssertionError(f"Internal bare FASTA mismatch for #{idx:02d} {iid}")
        if int_map.get(his_id) != seq_his6:
            raise AssertionError(f"Internal His6 FASTA mismatch for #{idx:02d} {his_id}")

        pse_file = pse_dir / f"{idx:02d}_{ext}.pse"
        if not pse_file.is_file() or pse_file.stat().st_size <= 0:
            raise AssertionError(f"Missing or empty PSE: {pse_file}")
        pse_sizes[pse_file.name] = int(pse_file.stat().st_size)

    return {
        "n_constructs": len(tsv_rows),
        "fasta_tsv_exact_matches": len(tsv_rows),
        "nonempty_pse_count": len(pse_sizes),
        "pse_sizes": pse_sizes,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Append 3 thick-core trimers + 3 matched Mo monomers to wetlab panel.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--panel-dir", type=Path, default=PANEL_DIR_DEFAULT)
    ap.add_argument("--thick-core-pse-dir", type=Path, default=THICK_CORE_PSE_DIR_DEFAULT)
    ap.add_argument("--skip-work-pymol", action="store_true")
    args = ap.parse_args(argv)

    records = extract_and_verify_constructs(args.repo_root)
    mo_records = [r for r in records if r["oligomer_code"] == "Mo"]
    pymol_res: list[dict[str, Any]] = []
    if not args.skip_work_pymol:
        pymol_res = build_monomer_pses_on_work(
            mo_records,
            panel_dir=args.panel_dir,
            repo_root=args.repo_root,
        )
    append_res = append_to_panel_files(
        records,
        panel_dir=args.panel_dir,
        thick_core_pse_dir=args.thick_core_pse_dir,
        copy_trimer_pses=True,
    )
    verify_res = verify_panel_outputs(args.panel_dir, expected_count=22)
    print(
        json.dumps(
            {
                "records_summary": [
                    {
                        "order_index": r["order_index"],
                        "external_name": r["external_name"],
                        "seq_len_aa": r["seq_len_aa"],
                        "ordered_len_aa": r["ordered_len_aa"],
                        "n_cys": r["n_cys"],
                        "n_pro_native_gal3c": r["n_pro_native_gal3c"],
                        "n_denovo_pro": r["n_denovo_pro"],
                        "n_sequons_bare": r["n_sequons_bare"],
                        "his6_junction_sequons": r["his6_junction_sequons"],
                    }
                    for r in records
                ],
                "pymol_monomer_pses": pymol_res,
                "append_res": append_res,
                "verify_res": verify_res,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
