#!/usr/bin/env python3
"""Score Mini-Gal3 v2 Stage 1B Holo 3x free-head AF3 outputs (`Sushi 4 + A3G3F`, ZERO stalk) on `work` & render `.pse`s."""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import score_fixed_head_stage1b_holo as s1b_fht  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_OUT_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot" / "stage1b_holo3x"
)
DEFAULT_PSE_DEST_DIR: Path = (
    REPO_ROOT / "glyco_binders" / "results" / "mg3v2_3helix_stage1b_2026-12-01"
)
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")
BINDER_CHAINS: tuple[str, str, str] = ("B", "C", "D")
GLYCAN_CHAINS_A3G3F: tuple[str, ...] = opta_sc.GLYCAN_CHAINS_A3G3F

# 1KJL 145..187 (`IALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ`, 43 aa) on w16b ref Chain B..D
MG3V2_REF_S36_SPAN_1BASED: tuple[tuple[int, int], ...] = ((20, 62),)

MG3V2_JOB_NAME_RE = re.compile(
    r"^(?P<cand_id>.+?)(?:_headonly)?_holo_3x_n624_a3g3f_s(?P<seed>\d+)$"
)

STAGE1B_MG3V2_FIELDS: tuple[str, ...] = (
    *s1b_fht.STAGE1B_SUMMARY_FIELDS,
    "bin_id",
    "bb_id",
    "n_intact_ge_3",
    "core_gates_pass",
    "subunit_len",
    "s36_span_1based",
    "sequence",
)


def _infer_bin_and_bb_id(cand_id: str) -> tuple[str, str]:
    m_bin = re.match(r"^(bin\d+_\d+_\d+)_", str(cand_id).strip())
    bin_id = str(m_bin.group(1)) if m_bin else ""
    bb_id = re.sub(r"_(?:nat|sol\d+)$", "", str(cand_id).strip())
    return bin_id, bb_id


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent, default=str) + "\n", encoding="utf-8")
    return path


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in fieldnames})
    return path


def parse_mg3v2_stage1b_job_name(job_name: str) -> tuple[str, int]:
    """Parse `(cand_id, seed)` from Stage 1B Holo 3x directory names."""
    m = MG3V2_JOB_NAME_RE.match(str(job_name).strip())
    if not m:
        raise ValueError(f"Unrecognized Mini-Gal3 v2 Stage 1B Holo 3x job name: {job_name!r}")
    return str(m.group("cand_id")), int(m.group("seed"))


def _resolve_mg3v2_input_af3_json(out_dir: Path, shard_id: str, job_name: str) -> Path:
    cand_paths = [
        out_dir / "stage1b_holo3x_inputs" / f"{job_name}.json",
        out_dir / "stage1b_holo3x_shards" / shard_id / f"{job_name}.json",
        out_dir / "af3_ready" / "stage1_head_only" / "holo_3x_free_heads" / f"{job_name}.json",
    ]
    for p in cand_paths:
        if p.exists():
            return p
    return cand_paths[0]


def _extract_mg3v2_chain_b_meta(cif_path: Path) -> dict[str, Any]:
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    seq_b = "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in cx.all_chains["B"].resnames)
    meta = mg3v2.verify_v2_wt_motif_in_seq(seq_b, label=Path(cif_path).stem)
    s36_idx0 = int(meta["s36_start_idx0"])
    return {
        "sequence": seq_b,
        "subunit_len": len(seq_b),
        "s36_start_idx0": s36_idx0,
        "s36_span_1based": (s36_idx0 + 1, s36_idx0 + mg3v2.GAL3_V2_LEN),
    }


def score_single_mg3v2_stage1b_job(
    *,
    cand_id: str,
    seed: int,
    job_name: str,
    shard_id: str,
    pred_dir: Path,
    af3_json: Path,
    ref_cif: Path,
    ref_geom: Mapping[str, Any],
    full_bare_map: structure.FullBareStericMap | None,
    max_bond_len_A: float = 2.2,
    min_intact: int = 3,
    relax: bool = True,
    relaxer: rbs.PreScoreRelaxer | None = None,
    head_pose_rmsd_max_A: float = 2.0,
    head_pose_max_rot_deg: float = 15.0,
) -> dict[str, Any]:
    """Score one `(cand_id, seed)` Mini-Gal3 v2 Stage 1B Holo 3x prediction."""
    pooled = w16b.select_top_intact_across_seeds(
        [(int(seed), Path(pred_dir), Path(af3_json))],
        max_bond_len_A=float(max_bond_len_A),
    )
    best = pooled["best"]
    if best is None:
        return {
            "cand_id": cand_id,
            "seed": int(seed),
            "job_name": job_name,
            "shard_id": shard_id,
            "strategy": "mg3v2_split_nc_3h",
            "stage1b_pass": False,
            "core_gates_pass": False,
            "intact": False,
            "n_intact": 0,
            "n_intact_ge_3": False,
            "n_samples_inspected": int(pooled["n_inspected"]),
            "best_sample": "",
            "ranking_score": "",
            "reject_reasons": "BROKEN_GLYCAN_BONDS" if pooled["n_inspected"] > 0 else "MISSING_AF3_OUTPUTS",
            "scored_cif": "",
        }

    scored_cif = Path(best["cif"])
    if relax:
        rel_meta = dict(rbs.relax_cif_before_score(scored_cif, af3_json=best["af3_json"], relaxer=relaxer))
        scored_cif = Path(rel_meta["relaxed_cif"])

    sc = w16.score_wave16_complex_state(
        state_name="pos_n624_a3g3f",
        struct_path=scored_cif,
        summary_json=best["summary"],
        confidences_json=best["confidences"],
        af3_json=best["af3_json"],
        binder_chains=BINDER_CHAINS,
        requires_sushi4_lock=False,
        full_bare_map=full_bare_map,
        max_bond_len_A=float(max_bond_len_A),
    )

    b_meta = _extract_mg3v2_chain_b_meta(scored_cif)
    pose_ev = opta_sc.compute_head_pose_drift(
        scored_cif,
        Path(ref_cif),
        binder_chains=BINDER_CHAINS,
        head_res_ranges_1based=MG3V2_REF_S36_SPAN_1BASED,
        max_rmsd_A=float(head_pose_rmsd_max_A),
        max_rot_deg=float(head_pose_max_rot_deg),
    )
    local_ev = s1b_fht.compute_local_gal_head_pose_and_aligned_cterm(
        scored_cif,
        Path(ref_cif),
        ref_geom=ref_geom,
        head_res_ranges_1based=MG3V2_REF_S36_SPAN_1BASED,
        binder_chains=BINDER_CHAINS,
        local_rot_max_deg=float(head_pose_max_rot_deg),
    )
    cterm_ev = s1b_fht.compute_holo3x_cterm_cylindrical_coords(
        scored_cif,
        Path(ref_cif),
        ref_geom=ref_geom,
        binder_chains=BINDER_CHAINS,
    )

    cx_scored = structure.load_structure(
        scored_cif, target_chain="A", binder_chain="B", glycan_chain_ids=GLYCAN_CHAINS_A3G3F
    )
    present_gly = [c for c in GLYCAN_CHAINS_A3G3F if c in cx_scored.all_chains]
    sushi4_clash_22A = s1b_fht._count_chain_group_clashes(cx_scored, BINDER_CHAINS, ("A",), cutoff_A=2.2)
    glycan_clash_22A = s1b_fht._count_chain_group_clashes(cx_scored, BINDER_CHAINS, present_gly, cutoff_A=2.2)
    inter_binder_clash_22A = s1b_fht._count_intra_group_interchain_clashes(cx_scored, BINDER_CHAINS, cutoff_A=2.2)
    severe_clashes_18A = opta_sc.compute_interchain_severe_clashes(
        scored_cif, binder_chains=BINDER_CHAINS, cutoff_A=1.8
    )

    n_intact = int(pooled["n_intact"])
    n_intact_ge_3 = n_intact >= int(min_intact)
    n_gal = int(sc.get("n_gals_engaged_c45", 0))
    ch_pi = int(sc.get("ch_pi_trp_tyr_gal", 0))
    o4_ok = bool(sc.get("o4_hbond_ok", False))
    core_fuc = int(sc.get("core_fuc_c45", 0))
    core_cf = int(sc.get("core_cf_c45", 0))
    fb_clash_3A = int(sc.get("full_bare_clash_3A", 0))
    head_rot = bool(pose_ev["head_rotated"])
    local_pose_ok = bool(local_ev["local_gal_pose_ok"])

    core_reasons: list[str] = []
    if not bool(sc.get("intact", False)):
        core_reasons.append("broken_glycan_bonds")
    if not n_intact_ge_3:
        core_reasons.append(f"n_intact={n_intact}<{int(min_intact)}")
    if n_gal < 3:
        core_reasons.append(f"n_gal_engaged={n_gal}<3")
    if ch_pi < 3:
        core_reasons.append(f"ch_pi_trp_tyr_gal={ch_pi}<3")
    if not o4_ok:
        core_reasons.append("o4_hbond_ok=False")
    if core_fuc > 0:
        core_reasons.append(f"core_fuc_c45={core_fuc}>0")
    if core_cf > int(w16.WAVE16_COMPLEX_GATES["core_cf_c45_max"]):
        core_reasons.append(f"core_cf_c45={core_cf}>{int(w16.WAVE16_COMPLEX_GATES['core_cf_c45_max'])}")
    if sushi4_clash_22A > 0:
        core_reasons.append(f"sushi4_clash_22A={sushi4_clash_22A}>0")
    if glycan_clash_22A > 0:
        core_reasons.append(f"glycan_clash_22A={glycan_clash_22A}>0")
    if severe_clashes_18A > 0:
        core_reasons.append(f"severe_clashes_18A={severe_clashes_18A}>0")
    if fb_clash_3A > 0:
        core_reasons.append(f"full_bare_clash_3A={fb_clash_3A}>0")

    core_gates_pass = len(core_reasons) == 0
    reasons = list(core_reasons)
    if not local_pose_ok:
        reasons.append(
            f"LOCAL_GAL_POSE_DRIFT(rmsd={local_ev['local_gal_head_rmsd_mean_A']:.2f}A,rot={local_ev['local_gal_head_rot_max_deg']:.1f}deg)"
        )

    pg = sc.get("per_gal_iptm") or {}
    per_rmsd = pose_ev.get("per_head_rmsd_A") or {}
    per_rot = pose_ev.get("per_head_rot_deg") or {}
    pc = cterm_ev["per_chain"]
    ha = local_ev["head_aligned_cterm"]
    bin_id, bb_id = _infer_bin_and_bb_id(cand_id)

    return {
        "cand_id": cand_id,
        "bb_id": bb_id,
        "bin_id": bin_id,
        "seed": int(seed),
        "job_name": job_name,
        "shard_id": shard_id,
        "strategy": "mg3v2_split_nc_3h",
        "stage1b_pass": len(reasons) == 0,
        "core_gates_pass": core_gates_pass,
        "intact": bool(sc.get("intact", False)),
        "n_intact": n_intact,
        "n_intact_ge_3": n_intact_ge_3,
        "n_samples_inspected": int(pooled["n_inspected"]),
        "best_sample": str(best["sample_name"]),
        "ranking_score": round(float(best["ranking_score"]), 4),
        "n_gal_engaged": n_gal,
        "ch_pi_trp_tyr_gal": ch_pi,
        "o4_hbond_ok": o4_ok,
        "gal_iptm_mean": sc.get("gal_iptm_mean", ""),
        "per_gal_iptm_L": pg.get("L", ""),
        "per_gal_iptm_M": pg.get("M", ""),
        "per_gal_iptm_N": pg.get("N", ""),
        "min_gal_o34_dist_A": sc.get("min_gal_o34_dist_A", ""),
        "local_gal_head_rmsd_mean_A": local_ev["local_gal_head_rmsd_mean_A"],
        "local_gal_head_rmsd_max_A": local_ev["local_gal_head_rmsd_max_A"],
        "local_gal_head_rot_max_deg": local_ev["local_gal_head_rot_max_deg"],
        "local_gal_pose_ok": local_pose_ok,
        "head_aligned_cterm_r_mean_A": local_ev["head_aligned_cterm_r_mean_A"],
        "head_aligned_cterm_z_mean_A": local_ev["head_aligned_cterm_z_mean_A"],
        "head_aligned_cterm_r_B_A": ha["B"]["r_A"],
        "head_aligned_cterm_z_B_A": ha["B"]["z_A"],
        "head_aligned_cterm_r_C_A": ha["C"]["r_A"],
        "head_aligned_cterm_z_C_A": ha["C"]["z_A"],
        "head_aligned_cterm_r_D_A": ha["D"]["r_A"],
        "head_aligned_cterm_z_D_A": ha["D"]["z_A"],
        "head_aligned_in_landing_zone": local_ev["head_aligned_in_landing_zone"],
        "head_pose_rmsd_A": pose_ev["head_pose_rmsd_A"],
        "head_pose_max_rot_deg": pose_ev["head_pose_max_rot_deg"],
        "head_rotated": head_rot,
        "per_head_rmsd_B_A": per_rmsd.get("B", ""),
        "per_head_rmsd_C_A": per_rmsd.get("C", ""),
        "per_head_rmsd_D_A": per_rmsd.get("D", ""),
        "per_head_rot_B_deg": per_rot.get("B", ""),
        "per_head_rot_C_deg": per_rot.get("C", ""),
        "per_head_rot_D_deg": per_rot.get("D", ""),
        "cterm_r_B_A": pc["B"]["r_A"],
        "cterm_z_B_A": pc["B"]["z_A"],
        "cterm_r_C_A": pc["C"]["r_A"],
        "cterm_z_C_A": pc["C"]["z_A"],
        "cterm_r_D_A": pc["D"]["r_A"],
        "cterm_z_D_A": pc["D"]["z_A"],
        "cterm_r_min_A": cterm_ev["cterm_r_min_A"],
        "cterm_r_mean_A": cterm_ev["cterm_r_mean_A"],
        "cterm_r_max_A": cterm_ev["cterm_r_max_A"],
        "cterm_z_min_A": cterm_ev["cterm_z_min_A"],
        "cterm_z_mean_A": cterm_ev["cterm_z_mean_A"],
        "cterm_z_max_A": cterm_ev["cterm_z_max_A"],
        "cterm_pair_dist_min_A": cterm_ev["cterm_pair_dist_min_A"],
        "cterm_pair_dist_mean_A": cterm_ev["cterm_pair_dist_mean_A"],
        "cterm_pair_dist_max_A": cterm_ev["cterm_pair_dist_max_A"],
        "cterm_in_landing_zone": cterm_ev["cterm_in_landing_zone"],
        "core_fuc_c45": core_fuc,
        "core_cf_c45": core_cf,
        "sushi4_clash_22A": sushi4_clash_22A,
        "glycan_clash_22A": glycan_clash_22A,
        "inter_binder_clash_22A": inter_binder_clash_22A,
        "severe_clashes_18A": severe_clashes_18A,
        "full_bare_clash_3A": fb_clash_3A,
        "binder_target_iptm": sc.get("binder_target_iptm", ""),
        "sushi4_polar_bsa_A2": sc.get("sushi4_polar_bsa_A2", ""),
        "sushi4_hyd_bsa_A2": sc.get("sushi4_hyd_bsa_A2", ""),
        "subunit_len": b_meta["subunit_len"],
        "s36_span_1based": f"{b_meta['s36_span_1based'][0]}..{b_meta['s36_span_1based'][1]}",
        "sequence": b_meta["sequence"],
        "reject_reasons": "; ".join(reasons),
        "scored_cif": str(scored_cif),
    }


def render_mg3v2_stage1b_pses(
    rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    render_all_core_pass: bool = True,
    pse_top_k_per_bin: int | None = None,
) -> list[str]:
    """Render PyMOL `.pse` files for passing Stage 1B Holo 3x Mini-Gal3 v2 models."""
    pse_work_dir = Path(out_dir) / "stage1b_pse_rendered"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir = Path(pse_dest_dir)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = []
    seen_bbs_by_bin: dict[str, set[str]] = {}
    for r in rows:
        passed = bool(r.get("core_gates_pass")) if render_all_core_pass else bool(r.get("stage1b_pass"))
        if not passed:
            continue
        cif_p = str(r.get("scored_cif") or "")
        if not cif_p or not Path(cif_p).exists():
            continue
        cid = str(r["cand_id"])
        if pse_top_k_per_bin is not None and int(pse_top_k_per_bin) > 0:
            bin_key = str(r.get("bin_id") or "all")
            bb_key = str(r.get("bb_id") or re.sub(r"_(?:nat|sol\d+)$", "", cid))
            seen = seen_bbs_by_bin.setdefault(bin_key, set())
            if bb_key in seen or len(seen) >= int(pse_top_k_per_bin):
                continue
            seen.add(bb_key)
        seed = int(r["seed"])
        span_txt = str(r.get("s36_span_1based") or "")
        lo, hi = [int(x) for x in span_txt.split("..")]
        sub_len = int(r["subunit_len"])
        fname = f"mg3v2_stage1b_holo3x_{cid}_s{seed}.pse"
        specs.append(
            {
                "cand_id": cid,
                "seed": seed,
                "cif_path": cif_p,
                "pse_work": str(pse_work_dir / fname),
                "pse_dest": str(pse_dest_dir / fname),
                "s36_lo": lo,
                "s36_hi": hi,
                "c_lo": max(1, sub_len - 2),
                "c_hi": sub_len,
            }
        )

    if not specs:
        return []
    if not Path(pymol_py).exists():
        raise FileNotFoundError(f"PyMOL python not found at {pymol_py}")

    spec_path = pse_work_dir / "stage1b_render_specs.json"
    _write_json(spec_path, specs)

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
    cmd.save(sp["pse_work"])
    print("RENDERED_PSE", sp["pse_work"], flush=True)
"""
    script_path = pse_work_dir / "_render_stage1b_pse.py"
    script_path.write_text(pymol_code.lstrip(), encoding="utf-8")
    proc = subprocess.run([str(pymol_py), str(script_path), str(spec_path)], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL Stage 1B rendering failed:\n{proc.stdout}\n{proc.stderr}")

    rendered: list[str] = []
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
        rendered.append(str(sp["pse_dest"]))
    return rendered


def score_mg3v2_stage1b_outputs(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    out_colab_dir: Path | None = None,
    shard_glob: str = "mg3v2_w1_stage1b_holo3x_*",
    ref_cif: Path = DEFAULT_REF_CIF,
    full_bare_cif: Path | None = None,
    summary_tsv: Path | None = None,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    max_bond_len_A: float = 2.2,
    min_intact: int = 3,
    relax: bool = True,
    render_pse: bool = True,
    pse_top_k_per_bin: int | None = None,
    relaxer: rbs.PreScoreRelaxer | None = None,
    head_pose_rmsd_max_A: float = 2.0,
    head_pose_max_rot_deg: float = 15.0,
) -> dict[str, Any]:
    """Score all completed Mini-Gal3 v2 Stage 1B Holo 3x shards and render passing `.pse`s."""
    out_dir = Path(out_dir)
    colab_root = Path(out_colab_dir) if out_colab_dir is not None else (out_dir / "stage1b_holo3x_af3_out_colab")
    tsv_path = Path(summary_tsv) if summary_tsv is not None else (out_dir / "stage1b_holo3x_summary.tsv")

    ref_geom = s1a._extract_w16b_axis_and_chain_b_ref(ref_cif)
    fb_map: structure.FullBareStericMap | None = None
    try:
        fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
        fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
    except FileNotFoundError:
        fb_map = None

    jobs: list[tuple[str, str, int, Path]] = []
    for shard_dir in sorted(colab_root.glob(shard_glob)):
        val_dir = shard_dir / "val_af3"
        if not val_dir.is_dir():
            continue
        for pdir in sorted(val_dir.iterdir()):
            if not pdir.is_dir():
                continue
            try:
                cid, seed = parse_mg3v2_stage1b_job_name(pdir.name)
            except ValueError:
                continue
            if w16b._is_af3_job_complete(pdir, num_samples=1):
                jobs.append((shard_dir.name, cid, seed, pdir))

    if not jobs:
        raise FileNotFoundError(f"No completed Mini-Gal3 v2 Stage 1B Holo 3x AF3 outputs found under {colab_root}")

    owned_relaxer = (
        rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
        if (relax and relaxer is None)
        else None
    )
    active_relaxer = relaxer if relaxer is not None else owned_relaxer
    rows: list[dict[str, Any]] = []
    try:
        for shard_id, cid, seed, pdir in jobs:
            af3_json = _resolve_mg3v2_input_af3_json(out_dir, shard_id, pdir.name)
            row = score_single_mg3v2_stage1b_job(
                cand_id=cid,
                seed=seed,
                job_name=pdir.name,
                shard_id=shard_id,
                pred_dir=pdir,
                af3_json=af3_json,
                ref_cif=ref_cif,
                ref_geom=ref_geom,
                full_bare_map=fb_map,
                max_bond_len_A=max_bond_len_A,
                min_intact=min_intact,
                relax=relax,
                relaxer=active_relaxer,
                head_pose_rmsd_max_A=head_pose_rmsd_max_A,
                head_pose_max_rot_deg=head_pose_max_rot_deg,
            )
            rows.append(row)
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    rows.sort(
        key=lambda r: (
            0 if r.get("core_gates_pass") else 1,
            0 if r.get("stage1b_pass") else 1,
            0 if r.get("intact") else 1,
            -int(r.get("n_gal_engaged") or 0),
            float(
                r.get("local_gal_head_rmsd_mean_A")
                if r.get("local_gal_head_rmsd_mean_A") not in ("", None)
                else 99.9
            ),
            -float(r.get("gal_iptm_mean") if r.get("gal_iptm_mean") not in ("", None) else 0.0),
            str(r["cand_id"]),
            int(r["seed"]),
        )
    )
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx

    _write_tsv(tsv_path, rows, STAGE1B_MG3V2_FIELDS)

    rendered_pses: list[str] = []
    if render_pse:
        rendered_pses = render_mg3v2_stage1b_pses(
            rows,
            out_dir=out_dir,
            pse_dest_dir=pse_dest_dir,
            pymol_py=pymol_py,
            render_all_core_pass=True,
            pse_top_k_per_bin=pse_top_k_per_bin,
        )

    by_cand: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_cand.setdefault(str(r["cand_id"]), []).append(r)

    passing_cands: list[str] = []
    any_seed_core_pass: list[str] = []
    all_seed_core_pass: list[str] = []
    for cid in sorted(by_cand):
        c_rows = by_cand[cid]
        if all(bool(r.get("stage1b_pass", False)) for r in c_rows):
            passing_cands.append(cid)
        if all(bool(r.get("core_gates_pass", False)) for r in c_rows):
            all_seed_core_pass.append(cid)
        if any(bool(r.get("core_gates_pass", False)) for r in c_rows):
            any_seed_core_pass.append(cid)

    payload = {
        "scored_utc": _utc_now(),
        "out_dir": str(out_dir),
        "ref_cif": str(ref_cif),
        "summary_tsv": str(tsv_path),
        "n_job_rows": len(rows),
        "n_unique_designs": len(by_cand),
        "n_job_rows_stage1b_pass": sum(1 for r in rows if r.get("stage1b_pass")),
        "n_job_rows_core_pass": sum(1 for r in rows if r.get("core_gates_pass")),
        "passing_cand_ids": passing_cands,
        "all_seed_core_passing_cand_ids": all_seed_core_pass,
        "any_seed_core_passing_cand_ids": any_seed_core_pass,
        "rendered_pses": rendered_pses,
        "rows": rows,
    }
    _write_json(tsv_path.with_suffix(".json"), payload)
    return payload


def run_remote_on_work(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    shard_glob: str = "mg3v2_w1_stage1b_holo3x_*",
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    relax: bool = True,
    render_pse: bool = True,
    pse_top_k_per_bin: int | None = None,
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync Stage 1B Holo 3x scripts & Colab outputs to `work`, score & render on `work`, and pull back."""
    out_dir = Path(out_dir).resolve()
    pse_dest_dir = Path(pse_dest_dir).resolve()
    rel_out = out_dir.relative_to(REPO_ROOT)
    rel_pse = pse_dest_dir.relative_to(REPO_ROOT)
    work_out = f"{work_repo}/{rel_out}"
    work_pse = f"{work_repo}/{rel_pse}"

    subprocess.run(
        [
            "rsync",
            "-a",
            str(GLYCO_SCRIPTS_DIR / "score_optA_holo_a3g3f.py"),
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage1a_apo.py"),
            str(GLYCO_SCRIPTS_DIR / "score_fixed_head_stage1b_holo.py"),
            str(GLYCO_SCRIPTS_DIR / "score_mg3v2_stage1b_holo3x.py"),
            f"{work_host}:{work_repo}/glyco_binders/scripts/",
        ],
        check=True,
    )
    sync_items = [
        p
        for p in (
            out_dir / "stage1b_holo3x_manifest.json",
            out_dir / "stage1b_holo3x_inputs",
            out_dir / "stage1b_holo3x_shards",
            out_dir / "stage1b_holo3x_af3_out_colab",
        )
        if p.exists()
    ]
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=*.tar.gz",
            *[str(p) for p in sync_items],
            f"{work_host}:{work_out}/",
        ],
        check=True,
    )
    relax_flag = "--relax" if relax else "--no-relax"
    render_flag = "--render-pse" if render_pse else "--no-render-pse"
    topk_flag = f"--pse-top-k-per-bin {int(pse_top_k_per_bin)}" if pse_top_k_per_bin is not None else ""
    remote_cmd = (
        f"cd {work_repo} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/score_mg3v2_stage1b_holo3x.py "
        f"--out-dir {work_out} --shard-glob '{shard_glob}' --pse-dest-dir {work_pse} "
        f"{relax_flag} {render_flag} {topk_flag}"
    )
    proc = subprocess.run(["ssh", work_host, remote_cmd], text=True, capture_output=True, check=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-a",
            f"{work_host}:{work_out}/stage1b_holo3x_summary.tsv",
            f"{work_host}:{work_out}/stage1b_holo3x_summary.json",
            f"{out_dir}/",
        ],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", f"{work_host}:{work_out}/stage1b_holo3x_af3_out_colab/", f"{out_dir}/stage1b_holo3x_af3_out_colab/"],
        check=True,
    )
    subprocess.run(
        ["rsync", "-a", f"{work_host}:{work_pse}/", f"{pse_dest_dir}/"],
        check=True,
    )
    return json.loads(proc.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Mini-Gal3 v2 Stage 1B Holo 3x AF3 outputs & render .pse files.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out-colab-dir", type=Path, default=None)
    ap.add_argument("--shard-glob", type=str, default="mg3v2_w1_stage1b_holo3x_*")
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--summary-tsv", type=Path, default=None)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--pymol-python", type=Path, default=DEFAULT_PYMOL_PYTHON)
    ap.add_argument("--max-bond-len-A", type=float, default=2.2)
    ap.add_argument("--min-intact", type=int, default=3)
    ap.add_argument("--head-pose-rmsd-max-A", type=float, default=2.0)
    ap.add_argument("--head-pose-max-rot-deg", type=float, default=15.0)
    ap.add_argument("--relax", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render-pse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pse-top-k-per-bin", type=int, default=None)
    ap.add_argument("--remote-work", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        res = run_remote_on_work(
            out_dir=args.out_dir,
            shard_glob=args.shard_glob,
            pse_dest_dir=args.pse_dest_dir,
            relax=args.relax,
            render_pse=args.render_pse,
            pse_top_k_per_bin=args.pse_top_k_per_bin,
        )
        print(json.dumps(res, indent=2))
        return 0

    res = score_mg3v2_stage1b_outputs(
        out_dir=args.out_dir,
        out_colab_dir=args.out_colab_dir,
        shard_glob=args.shard_glob,
        ref_cif=args.ref_cif,
        full_bare_cif=args.full_bare_cif,
        summary_tsv=args.summary_tsv,
        pse_dest_dir=args.pse_dest_dir,
        pymol_py=args.pymol_python,
        max_bond_len_A=args.max_bond_len_A,
        min_intact=args.min_intact,
        relax=args.relax,
        render_pse=args.render_pse,
        pse_top_k_per_bin=args.pse_top_k_per_bin,
        head_pose_rmsd_max_A=args.head_pose_rmsd_max_A,
        head_pose_max_rot_deg=args.head_pose_max_rot_deg,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
