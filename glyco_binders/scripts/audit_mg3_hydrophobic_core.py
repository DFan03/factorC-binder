#!/usr/bin/env python3
"""Hydrophobic-Core & Helix-to-Sheet Support Filter for Mini-Gal3 Stage-1B Holo 3x passers.

Audits every Stage-1B passing head (intact glycan, 3/3 Gal engaged, 0 clashes) across:
  1. `glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_summary.tsv` (work wave)
  2. `glyco_binders/runs/mini_gal3_div_75_120/colab_rfd4_stage1/stage1b_holo3x_summary.tsv` (Colab wave)
  3. `glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/stage1b_holo3x_summary.tsv` (v2 pilot 3-helix)

Measures directly on the AF3 predicted structures (isolated monomer chains B/C/D of Stage-1B
Holo 3x complex, plus Stage-1A Apo monomer when available):
  - `n_buried_hydrophobic`: count of V/I/L/M/F/W/Y/A residues with SASA < 20.0 A^2 (>= 10)
  - `helix_to_sheet_contacts_45A`: heavy-atom contacts < 4.5 A between backing alpha-helices
    (designed residues in contiguous H runs >= 5 aa) and the S3-S6 beta-sheet motif (>= 40)
  - `apo_pLDDT`: Stage-1A AF3 apo monomer mean pLDDT (>= 85.0)
  - `helix_frac`: fraction of residues in alpha-helix runs >= 5 aa (>= 0.35)

Saves full audit TSV to `hydrophobic_core_audit.tsv` and renders/copies `.pse` files ONLY for
strict passers into the clean output folder on `<CONTROL_HOST>` (no Mac rsync).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import solubility, structure  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402

HYD_CORE_AA1: frozenset[str] = frozenset("VILMFWYA")
BINDER_CHAINS: tuple[str, str, str] = ("B", "C", "D")
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")
DEFAULT_OUT_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "results" / "hydrophobic_core_passers_2026-12-02"
)

GATE_THRESHOLDS: dict[str, float] = {
    "n_buried_hydrophobic_min": 10,
    "helix_to_sheet_contacts_45A_min": 40,
    "apo_pLDDT_min": 85.0,
    "helix_frac_min": 0.35,
}

AUDIT_TSV_FIELDS: tuple[str, ...] = (
    "wave",
    "cand_id",
    "seed",
    "subunit_len",
    "s36_span_1based",
    "gal_iptm_mean",
    "local_gal_head_rmsd_mean_A",
    "apo_pLDDT",
    "n_buried_hydrophobic",
    "n_buried_hydrophobic_B",
    "n_buried_hydrophobic_C",
    "n_buried_hydrophobic_D",
    "apo_n_buried_hydrophobic",
    "helix_to_sheet_contacts_45A",
    "helix_to_sheet_contacts_B",
    "helix_to_sheet_contacts_C",
    "helix_to_sheet_contacts_D",
    "apo_helix_to_sheet_contacts_45A",
    "helix_to_s36_strand_contacts_45A",
    "helix_to_s36_fface_contacts_45A",
    "helix_frac",
    "helix_frac_designed",
    "apo_helix_frac",
    "n_backing_helices",
    "rg_norm",
    "hydrophobic_core_pass",
    "reject_reasons",
    "pse_filename",
    "scored_cif",
    "apo_cif",
)


def parse_s36_span_1based(span_txt: str, seq: str) -> tuple[int, int]:
    """Return `(s36_idx0, s36_len)` from `lo..hi` string or motif lookup in `seq`."""
    txt = str(span_txt or "").strip()
    if ".." in txt:
        lo_s, hi_s = txt.split("..", 1)
        lo, hi = int(lo_s), int(hi_s)
        if 1 <= lo <= hi <= len(seq):
            return lo - 1, hi - lo + 1
    meta = mg3v2.verify_v2_wt_motif_in_seq(seq, label="s36_lookup")
    return int(meta["s36_start_idx0"]), int(mg3v2.GAL3_V2_LEN)


def _compute_residue_abs_sasa(ch: structure.ChainAtoms) -> np.ndarray:
    """Compute per-residue Shrake-Rupley SASA (A^2, probe=1.4 A) on an isolated chain."""
    n_res = int(ch.n_res)
    if n_res == 0 or len(ch.xyz) == 0:
        return np.zeros(n_res, dtype=np.float64)
    radii = np.array(
        [solubility.VDW.get(str(e).strip().upper(), 1.70) for e in ch.elements],
        dtype=np.float64,
    )
    atom_sa = solubility.atom_sasa(ch.xyz, radii, probe=1.4)
    res_sa = np.zeros(n_res, dtype=np.float64)
    for ri in range(n_res):
        res_sa[ri] = float(atom_sa[ch.atom_res == ri].sum())
    return res_sa


def _count_heavy_atom_contacts(
    ch: structure.ChainAtoms,
    res_a: Sequence[int],
    res_b: Sequence[int],
    *,
    cutoff_A: float = 4.5,
) -> int:
    """Count heavy-atom pairs between residue index sets `res_a` and `res_b` with dist < cutoff_A."""
    if not res_a or not res_b:
        return 0
    xyz_a_list = [ch.xyz[ch.atom_res == ri] for ri in res_a]
    xyz_b_list = [ch.xyz[ch.atom_res == ri] for ri in res_b]
    xyz_a_list = [a for a in xyz_a_list if len(a) > 0]
    xyz_b_list = [b for b in xyz_b_list if len(b) > 0]
    if not xyz_a_list or not xyz_b_list:
        return 0
    xyz_a = np.vstack(xyz_a_list)
    xyz_b = np.vstack(xyz_b_list)
    dmat = np.linalg.norm(xyz_a[:, None, :] - xyz_b[None, :, :], axis=-1)
    return int(np.sum(dmat < float(cutoff_A)))


def measure_chain_hydrophobic_core(
    ch: structure.ChainAtoms,
    *,
    s36_span_1based: str = "",
    sasa_buried_cutoff_A2: float = 20.0,
    contact_cutoff_A: float = 4.5,
) -> dict[str, Any]:
    """Measure buried hydrophobic core, helix fraction, and helix-to-S3S6 contacts on one chain."""
    if ch is None or ch.n_res == 0:
        raise ValueError("Empty chain passed to measure_chain_hydrophobic_core")
    seq = "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    if "X" in seq:
        raise ValueError(f"Unknown residue in chain {ch.chain_id}: {seq}")

    s36_idx0, s36_len = parse_s36_span_1based(s36_span_1based, seq)
    s36_set = set(range(s36_idx0, s36_idx0 + s36_len))
    des_set = set(range(ch.n_res)) - s36_set

    res_sa = _compute_residue_abs_sasa(ch)
    buried_hyd_idx = [
        ri
        for ri in range(ch.n_res)
        if seq[ri] in HYD_CORE_AA1 and float(res_sa[ri]) < float(sasa_buried_cutoff_A2)
    ]

    ss_codes = mg3v2._assign_residue_ss(ch)
    helix_runs_des = mg3v2._contiguous_runs(ss_codes, "H", 5, des_set)
    helix_runs_10_des = mg3v2._contiguous_runs(ss_codes, "H", 10, des_set)
    helix_runs_all = mg3v2._contiguous_runs(ss_codes, "H", 5, set(range(ch.n_res)))

    helix_res_des = sorted({i for run in helix_runs_des for i in run})
    helix_res_all = sorted({i for run in helix_runs_all for i in run})

    helix_frac = float(len(helix_res_all)) / float(ch.n_res)
    helix_frac_designed = float(len(helix_res_des)) / float(max(1, len(des_set)))

    s36_all_idx = sorted(s36_set)
    s36_strand_idx = [i for i in s36_all_idx if ss_codes[i] == "E"]
    s36_fface_idx = [
        s36_idx0 + off
        for off in mg3v2.GAL3_V2_FFACE_HYD_LOCAL_IDX0
        if 0 <= (s36_idx0 + off) < ch.n_res
    ]

    h2s_contacts = _count_heavy_atom_contacts(
        ch, helix_res_des, s36_all_idx, cutoff_A=contact_cutoff_A
    )
    h2s_strand_contacts = _count_heavy_atom_contacts(
        ch, helix_res_des, s36_strand_idx, cutoff_A=contact_cutoff_A
    )
    h2s_fface_contacts = _count_heavy_atom_contacts(
        ch, helix_res_des, s36_fface_idx, cutoff_A=contact_cutoff_A
    )

    ca_pts = ch.ca_coords()
    if len(ca_pts) == ch.n_res and ch.n_res > 0:
        rg = float(np.sqrt(np.mean(np.sum((ca_pts - ca_pts.mean(axis=0)) ** 2, axis=1))))
        rg_norm = rg / (2.2 * (float(ch.n_res) ** 0.38))
    else:
        rg_norm = 0.0

    return {
        "seq": seq,
        "seq_len": int(ch.n_res),
        "s36_idx0": s36_idx0,
        "s36_len": s36_len,
        "n_buried_hydrophobic": len(buried_hyd_idx),
        "buried_hydrophobic_res_1based": [i + 1 for i in buried_hyd_idx],
        "helix_to_sheet_contacts_45A": h2s_contacts,
        "helix_to_s36_strand_contacts_45A": h2s_strand_contacts,
        "helix_to_s36_fface_contacts_45A": h2s_fface_contacts,
        "helix_frac": round(helix_frac, 4),
        "helix_frac_designed": round(helix_frac_designed, 4),
        "n_backing_helices_ge5": len(helix_runs_des),
        "n_backing_helices_ge10": len(helix_runs_10_des),
        "rg_norm": round(rg_norm, 4),
    }


def load_apo_lookup(
    apo_tsvs: Sequence[tuple[str, Path]],
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, dict[str, Any]]:
    """Load `(apo_pLDDT, apo_cif)` keyed by `cand_id` (and `(wave, cand_id)`)."""
    lookup: dict[str, dict[str, Any]] = {}
    for wave, tsv_path in apo_tsvs:
        if not tsv_path.exists():
            continue
        with tsv_path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                cid = str(r.get("cand_id") or "").strip()
                if not cid:
                    continue
                plddt_raw = r.get("apo_pLDDT")
                if plddt_raw in (None, ""):
                    plddt_raw = r.get("apo_plddt")
                apo_plddt = float(plddt_raw) if plddt_raw not in (None, "", "NA") else None
                apo_cif = str(r.get("apo_cif") or "").strip()
                if apo_cif.startswith(f"{repo_root}/"):
                    cand_local = repo_root / apo_cif.removeprefix(f"{repo_root}/")
                    if cand_local.exists():
                        apo_cif = str(cand_local)
                elif apo_cif.startswith(f"{repo_root.parent}/"):
                    cand_local = repo_root / apo_cif.removeprefix(f"{repo_root.parent}/")
                    if cand_local.exists():
                        apo_cif = str(cand_local)
                entry = {
                    "wave": wave,
                    "apo_pLDDT": apo_plddt,
                    "apo_cif": apo_cif,
                }
                lookup[f"{wave}:{cid}"] = entry
                lookup.setdefault(cid, entry)
    return lookup


def collect_stage1b_passing_rows(
    stage1b_tsvs: Sequence[tuple[str, Path]],
    *,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Collect all Stage-1B passing rows (`stage1b_pass == True`) from the listed TSVs."""
    out: list[dict[str, Any]] = []
    for wave, tsv_path in stage1b_tsvs:
        if not tsv_path.exists():
            raise FileNotFoundError(f"Missing Stage-1B summary TSV: {tsv_path}")
        with tsv_path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                if str(r.get("stage1b_pass") or "").strip() != "True":
                    continue
                row = dict(r)
                row["wave"] = wave
                cif_raw = str(row.get("scored_cif") or "").strip()
                if cif_raw.startswith(f"{repo_root}/") and not Path(cif_raw).exists():
                    rel = cif_raw.removeprefix(f"{repo_root}/")
                    if (repo_root / rel).exists():
                        row["scored_cif"] = str(repo_root / rel)
                elif cif_raw.startswith(f"{repo_root.parent}/") and not Path(cif_raw).exists():
                    rel = cif_raw.removeprefix(f"{repo_root.parent}/")
                    if (repo_root / rel).exists():
                        row["scored_cif"] = str(repo_root / rel)
                out.append(row)
    return out


def audit_stage1b_row(
    row: Mapping[str, Any],
    *,
    apo_lookup: Mapping[str, Mapping[str, Any]],
    thresholds: Mapping[str, float] = GATE_THRESHOLDS,
) -> dict[str, Any]:
    """Audit one Stage-1B passing row against the hydrophobic-core & helix-to-sheet gate."""
    wave = str(row["wave"])
    cid = str(row["cand_id"])
    seed = int(row["seed"])
    scored_cif = Path(str(row["scored_cif"]))
    s36_span = str(row.get("s36_span_1based") or "")

    cx = structure.load_structure(
        scored_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None
    )
    per_chain: dict[str, dict[str, Any]] = {}
    for b_cid in BINDER_CHAINS:
        ch = cx.all_chains.get(b_cid)
        if ch is None or ch.n_res == 0:
            raise ValueError(f"{scored_cif}: missing binder chain {b_cid}")
        per_chain[b_cid] = measure_chain_hydrophobic_core(ch, s36_span_1based=s36_span)

    n_buried_min = min(per_chain[c]["n_buried_hydrophobic"] for c in BINDER_CHAINS)
    h2s_min = min(per_chain[c]["helix_to_sheet_contacts_45A"] for c in BINDER_CHAINS)
    h2s_strand_min = min(per_chain[c]["helix_to_s36_strand_contacts_45A"] for c in BINDER_CHAINS)
    h2s_fface_min = min(per_chain[c]["helix_to_s36_fface_contacts_45A"] for c in BINDER_CHAINS)
    helix_frac_min = min(per_chain[c]["helix_frac"] for c in BINDER_CHAINS)
    helix_frac_des_min = min(per_chain[c]["helix_frac_designed"] for c in BINDER_CHAINS)
    n_helices_min = min(per_chain[c]["n_backing_helices_ge5"] for c in BINDER_CHAINS)
    rg_norm_max = max(per_chain[c]["rg_norm"] for c in BINDER_CHAINS)

    apo_entry = apo_lookup.get(f"{wave}:{cid}") or apo_lookup.get(cid) or {}
    apo_plddt = apo_entry.get("apo_pLDDT")
    apo_cif_str = str(apo_entry.get("apo_cif") or "")
    apo_n_buried: int | str = ""
    apo_h2s: int | str = ""
    apo_helix_frac: float | str = ""
    if apo_cif_str and Path(apo_cif_str).exists():
        apo_cx = structure.load_structure(
            Path(apo_cif_str), target_chain="A", binder_chain="A", glycan_chain_ids=None
        )
        apo_ch = apo_cx.all_chains.get("A")
        if apo_ch is not None and apo_ch.n_res > 0:
            apo_m = measure_chain_hydrophobic_core(apo_ch, s36_span_1based=s36_span)
            apo_n_buried = int(apo_m["n_buried_hydrophobic"])
            apo_h2s = int(apo_m["helix_to_sheet_contacts_45A"])
            apo_helix_frac = float(apo_m["helix_frac"])

    reasons: list[str] = []
    if n_buried_min < int(thresholds["n_buried_hydrophobic_min"]):
        reasons.append(
            f"n_buried_hydrophobic={n_buried_min}<{int(thresholds['n_buried_hydrophobic_min'])}"
        )
    if h2s_min < int(thresholds["helix_to_sheet_contacts_45A_min"]):
        reasons.append(
            f"helix_to_sheet_contacts_45A={h2s_min}<{int(thresholds['helix_to_sheet_contacts_45A_min'])}"
        )
    if apo_plddt is None:
        reasons.append("apo_pLDDT=MISSING")
    elif float(apo_plddt) < float(thresholds["apo_pLDDT_min"]):
        reasons.append(f"apo_pLDDT={float(apo_plddt):.2f}<{float(thresholds['apo_pLDDT_min']):.1f}")
    if helix_frac_min < float(thresholds["helix_frac_min"]):
        reasons.append(f"helix_frac={helix_frac_min:.3f}<{float(thresholds['helix_frac_min']):.2f}")

    passed = len(reasons) == 0
    pse_filename = f"mg3v2_stage1b_holo3x_{cid}_s{seed}.pse" if passed else ""
    s36_idx0 = per_chain["B"]["s36_idx0"]
    s36_len = per_chain["B"]["s36_len"]

    return {
        "wave": wave,
        "cand_id": cid,
        "seed": seed,
        "subunit_len": int(per_chain["B"]["seq_len"]),
        "s36_span_1based": f"{s36_idx0 + 1}..{s36_idx0 + s36_len}",
        "gal_iptm_mean": row.get("gal_iptm_mean", ""),
        "local_gal_head_rmsd_mean_A": row.get("local_gal_head_rmsd_mean_A", ""),
        "apo_pLDDT": round(float(apo_plddt), 2) if apo_plddt is not None else "",
        "n_buried_hydrophobic": n_buried_min,
        "n_buried_hydrophobic_B": per_chain["B"]["n_buried_hydrophobic"],
        "n_buried_hydrophobic_C": per_chain["C"]["n_buried_hydrophobic"],
        "n_buried_hydrophobic_D": per_chain["D"]["n_buried_hydrophobic"],
        "apo_n_buried_hydrophobic": apo_n_buried,
        "helix_to_sheet_contacts_45A": h2s_min,
        "helix_to_sheet_contacts_B": per_chain["B"]["helix_to_sheet_contacts_45A"],
        "helix_to_sheet_contacts_C": per_chain["C"]["helix_to_sheet_contacts_45A"],
        "helix_to_sheet_contacts_D": per_chain["D"]["helix_to_sheet_contacts_45A"],
        "apo_helix_to_sheet_contacts_45A": apo_h2s,
        "helix_to_s36_strand_contacts_45A": h2s_strand_min,
        "helix_to_s36_fface_contacts_45A": h2s_fface_min,
        "helix_frac": round(helix_frac_min, 4),
        "helix_frac_designed": round(helix_frac_des_min, 4),
        "apo_helix_frac": apo_helix_frac,
        "n_backing_helices": n_helices_min,
        "rg_norm": round(rg_norm_max, 4),
        "hydrophobic_core_pass": passed,
        "reject_reasons": "; ".join(reasons),
        "pse_filename": pse_filename,
        "scored_cif": str(scored_cif),
        "apo_cif": apo_cif_str,
    }


def render_passer_pses(
    audited_rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    clean_existing_pse: bool = True,
) -> list[str]:
    """Render `.pse` files ONLY for strict `hydrophobic_core_pass == True` rows into `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if clean_existing_pse:
        for old_pse in out_dir.glob("*.pse"):
            old_pse.unlink()

    specs: list[dict[str, Any]] = []
    for r in audited_rows:
        if not bool(r.get("hydrophobic_core_pass")):
            continue
        cif_p = Path(str(r["scored_cif"]))
        if not cif_p.exists():
            raise FileNotFoundError(f"Missing scored_cif for passer {r['cand_id']}: {cif_p}")
        lo_s, hi_s = str(r["s36_span_1based"]).split("..", 1)
        sub_len = int(r["subunit_len"])
        fname = str(r["pse_filename"])
        specs.append(
            {
                "cand_id": str(r["cand_id"]),
                "seed": int(r["seed"]),
                "cif_path": str(cif_p),
                "pse_dest": str(out_dir / fname),
                "s36_lo": int(lo_s),
                "s36_hi": int(hi_s),
                "c_lo": max(1, sub_len - 2),
                "c_hi": sub_len,
            }
        )

    if not specs:
        return []
    if not Path(pymol_py).exists():
        raise FileNotFoundError(f"PyMOL python not found at {pymol_py}")

    spec_path = out_dir / "_render_passers_specs.json"
    spec_path.write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")

    pymol_code = """
import json, pathlib, sys
import pymol
pymol.finish_launching(['pymol', '-cq'])
from pymol import cmd

specs = json.loads(pathlib.Path(sys.argv[1]).read_text())
for sp in specs:
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.load(sp["cif_path"], "complex")
    cmd.hide("everything", "all")

    cmd.show("cartoon", "chain A")
    cmd.color("gray75", "chain A")
    cmd.set("cartoon_transparency", 0.25, "chain A")
    cmd.show("sticks", "chain E+F+G+H+I+J+K+L+M+N+O+P")
    cmd.color("paleyellow", "chain E+F+G+H+I+J+K+L+M")
    cmd.color("brightorange", "chain N+O+P")
    cmd.color("red", "chain G")

    cmd.select("binder_heads", "chain B+C+D")
    cmd.show("cartoon", "binder_heads")
    cmd.color("teal", "binder_heads")

    cmd.select("wt_s36_motif", f"(chain B+C+D) and resi {sp['s36_lo']}-{sp['s36_hi']}")
    cmd.color("marine", "wt_s36_motif")
    cmd.show("sticks", "wt_s36_motif and resn TRP and sidechain")

    cmd.select("cterm_exit", f"(chain B+C+D) and resi {sp['c_lo']}-{sp['c_hi']}")
    cmd.color("magenta", "cterm_exit")
    cmd.show("spheres", f"(chain B+C+D) and resi {sp['c_hi']} and name CA")
    cmd.set("sphere_scale", 0.55, f"(chain B+C+D) and resi {sp['c_hi']} and name CA")

    cmd.deselect()
    cmd.orient("all")
    cmd.zoom("all", 3.0)
    cmd.save(sp["pse_dest"])
    print("RENDERED_PSE", sp["pse_dest"], flush=True)
"""
    script_path = out_dir / "_render_passers_pymol.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run(
        [str(pymol_py), str(script_path), str(spec_path)],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL rendering failed:\n{proc.stdout}\n{proc.stderr}")

    script_path.unlink(missing_ok=True)
    spec_path.unlink(missing_ok=True)
    return [sp["pse_dest"] for sp in specs]


def write_audit_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh, fieldnames=list(AUDIT_TSV_FIELDS), delimiter="\t", extrasaction="ignore"
        )
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in AUDIT_TSV_FIELDS})
    return path


def run_audit(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    render_pse: bool = True,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
) -> dict[str, Any]:
    """Run full hydrophobic-core audit across all 3 Stage-1B waves and write TSV + passer PSEs."""
    stage1b_tsvs = [
        ("work_div", repo_root / "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_summary.tsv"),
        (
            "colab_rfd4",
            repo_root / "glyco_binders/runs/mini_gal3_div_75_120/colab_rfd4_stage1/stage1b_holo3x_summary.tsv",
        ),
        (
            "v2_pilot",
            repo_root / "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/stage1b_holo3x_summary.tsv",
        ),
    ]
    apo_tsvs = [
        ("work_div", repo_root / "glyco_binders/runs/mini_gal3_div_75_120/stage1a_apo_summary.tsv"),
        (
            "colab_rfd4",
            repo_root / "glyco_binders/runs/mini_gal3_div_75_120/colab_rfd4_stage1/stage1a_apo_summary.tsv",
        ),
        (
            "v2_pilot",
            repo_root / "glyco_binders/runs/mini_gal3_v2_pilot/stage1_monomer/stage1_apo_scored.tsv",
        ),
    ]

    apo_lookup = load_apo_lookup(apo_tsvs, repo_root=repo_root)
    stage1b_rows = collect_stage1b_passing_rows(stage1b_tsvs, repo_root=repo_root)
    audited = [audit_stage1b_row(r, apo_lookup=apo_lookup) for r in stage1b_rows]
    audited.sort(
        key=lambda r: (
            0 if r["hydrophobic_core_pass"] else 1,
            -int(r["helix_to_sheet_contacts_45A"]),
            -int(r["n_buried_hydrophobic"]),
            str(r["wave"]),
            str(r["cand_id"]),
            int(r["seed"]),
        )
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = write_audit_tsv(out_dir / "hydrophobic_core_audit.tsv", audited)

    rendered_pses: list[str] = []
    if render_pse:
        rendered_pses = render_passer_pses(audited, out_dir=out_dir, pymol_py=pymol_py)

    return {
        "n_inspected": len(audited),
        "n_pass": sum(1 for r in audited if r["hydrophobic_core_pass"]),
        "n_fail": sum(1 for r in audited if not r["hydrophobic_core_pass"]),
        "tsv_path": str(tsv_path),
        "out_dir": str(out_dir),
        "rendered_pses": rendered_pses,
        "rows": audited,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit Stage-1B Mini-Gal3 passers for hydrophobic core & helix-to-sheet support.")
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--pymol-python", type=Path, default=DEFAULT_PYMOL_PYTHON)
    ap.add_argument("--render-pse", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = run_audit(
        repo_root=args.repo_root,
        out_dir=args.out_dir,
        render_pse=args.render_pse,
        pymol_py=args.pymol_python,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
