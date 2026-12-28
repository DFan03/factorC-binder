#!/usr/bin/env python3
"""Wave 8: 3-State (`arm2+A3G3F`, `arm2+bare`, `N523+A3G3F`) AF3-Hallucination from Wave 7 Leads.

Implements Wave 8 architecture:
  - `load_wave8_seeds`: Load the 4 proven `0 C / 0 P / 0 sequon` Wave 7 leads from
    `glyco_binders/results/wave7_arm2_a3g3f_hall/wave7_master.tsv`, using `holo_struct`
    as `ref_cif` when present (`1` trajectory each x `90` steps = `4` trajectories total):
      * `w7_h1_7a` (`p2_hybsol1_7A_lmpnn_c1_direct`) -> `8A_lmpnn` (`ligand_mpnn_biased`, `2-1`)
      * `w7_h1_7b` (`p2_hybsol1_7B_carb_c1_direct`) -> `8B_carb` (`carb_blosum`, `2-1`)
      * `w7_h2_7a` (`p2_hybsol2_7A_lmpnn_c1_direct`) -> `8A_lmpnn` (`ligand_mpnn_biased`, `2-1`)
      * `w7_h1_7b_sol` (`p2_hybsol1_7B_carb_c1_solmpnn`) -> `8A_lmpnn` (`ligand_mpnn_biased`, `2-1`)
  - Stage 1 (`stage1_3state_af3hall`): 3-state `af3_hall` (`arm2+A3G3F`, `arm2+bare`,
    `N523+A3G3F` with `w_decoy_n523=2.5`, `decoy_n523_floor=0.20`) sharing ONE `AF3HotRunner`.
    Harvest `<= 12` direct checkpoints (`max_per_traj=3`, `min_hamming=4`, `0/0/0` hygiene,
    `bare_evaluated==True`, `decoy_n523_evaluated==True`, `arm2_ctld_contacts==0`),
    prioritizing `iptm_decoy_n523 <= 0.35` then descending `stage1_J`. Direct variants only.
  - Stage 2A (`stage2a_prep` -> `stage2a_af3` -> `stage2a_prep_reglyco` -> `stage2a_select_and_prep_2b`):
    `arm2+A3G3F` (`seed=1`), `arm2+bare` (`seed=1`), `N523+A3G3F` (`seed=1`) + CPU `ReGlyco`.
    Select Top `<= 6` finalists (`arm2_ctld_contacts == 0`, `glycan_contacts_45 >= 15`,
    `delta_vs_bare >= 0.20`, `decoy_n523_iptm <= 0.35`; fallback up to 4 sorted by lowest
    `decoy_n523_iptm` among `ctld==0 & delta_vs_bare>=0.20`).
  - Stage 2B (`stage2b_af3`, `tmol` + `sc_python` fallback, `compute_full_enzyme_clash`,
    orthogonal `Chai-1` on Top `<= 4` finalists, `stage2_report`):
    3-seed `arm2+A3G3F` & `arm2+bare` (`s1, s2, s3`), `arm2+A1G0F`, `arm2+A3G0F`, `N767+A3G3F`,
    `monomer`, `N-His6`, `C-His6`, full-enzyme Kabsch steric clash check, Chai-1 cross-check,
    and unified `wave8_master.tsv` / `stage_summary.tsv` / `wave8_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_physics as gp  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave4 as w4  # noqa: E402
import n624_glyco_wave5 as w5  # noqa: E402
import n624_glyco_wave6 as w6  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave8")

ARM2_LEN = 215
ARM2_N624_POS = 189
ARM2_S4_RANGE = (139, 201)
ARM2_CTLD_RANGE = (1, 129)
N523_LO = 473
N523_HI = 573
N523_POS = 51
A3G3F_N_SUGARS = 12
WAVE8_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048)

DEFAULT_MSA_JSON = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json"
DEFAULT_FULL_BARE_CIF = "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"
DEFAULT_TMP_ROOT = "<DATA_ROOT>/tmp"
DEFAULT_JAX_CACHE = "<DATA_ROOT>/tmp/jax_cache_af3"
DEFAULT_MPNN_DIR = "<DATA_ROOT>/pd/tools/LigandMPNN"
DEFAULT_MPNN_PY = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python"
DEFAULT_LIG_MPNN_CKPT = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
DEFAULT_WAVE7_MASTER = str(REPO_ROOT / "glyco_binders" / "results" / "wave7_arm2_a3g3f_hall" / "wave7_master.tsv")

# (seed_id, wave7_design_id, arm_name, mutation_method)
WAVE8_SEED_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("w7_h1_7a", "p2_hybsol1_7A_lmpnn_c1_direct", "8A_lmpnn", "ligand_mpnn_biased"),
    ("w7_h1_7b", "p2_hybsol1_7B_carb_c1_direct", "8B_carb", "carb_blosum"),
    ("w7_h2_7a", "p2_hybsol2_7A_lmpnn_c1_direct", "8A_lmpnn", "ligand_mpnn_biased"),
    ("w7_h1_7b_sol", "p2_hybsol1_7B_carb_c1_solmpnn", "8A_lmpnn", "ligand_mpnn_biased"),
)
WAVE8_ARMS: tuple[str, ...] = ("8A_lmpnn", "8B_carb")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _hamming_distance(seq_a: str, seq_b: str) -> int:
    if len(seq_a) != len(seq_b):
        return max(len(seq_a), len(seq_b))
    return sum(1 for a, b in zip(seq_a, seq_b) if a != b)


def _read_fasta_seq(path: Path) -> str:
    return "".join(
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(">")
    ).upper()


def _ensure_arm2_fasta(run: Path | None, out_dir: Path, arm2_fasta_arg: str = "") -> tuple[Path, str]:
    """Resolve or write the canonical 215-aa `arm2_436_650.fasta` and return `(path, seq)`."""
    if arm2_fasta_arg and Path(arm2_fasta_arg).exists():
        fa_p = Path(arm2_fasta_arg)
        seq = _read_fasta_seq(fa_p)
        if len(seq) != ARM2_LEN:
            raise ValueError(f"Expected {ARM2_LEN}-aa arm2 FASTA at {fa_p}, got {len(seq)} aa")
        return fa_p, seq

    if run is None:
        raise FileNotFoundError("Cannot resolve arm2_436_650.fasta without --run or --arm2-fasta")
    seq = w4._read_arm2_seq(run)
    if len(seq) != ARM2_LEN:
        raise ValueError(f"Expected {ARM2_LEN}-aa arm2 sequence from {run}, got {len(seq)} aa")
    fa_p = run / "targets" / "arm2_436_650.fasta"
    if not fa_p.exists():
        fa_p = out_dir / "inputs" / "arm2_436_650.fasta"
        fa_p.parent.mkdir(parents=True, exist_ok=True)
        fa_p.write_text(f">arm2_436_650\n{seq}\n", encoding="utf-8")
    return fa_p, seq


def _resolve_n523_seq(msa_json: Path | None, n523_fasta: str = "") -> str:
    """Resolve the 101-aa N523 window (`473..573`, residue 51 == `N`) from FASTA override or MSA JSON."""
    if n523_fasta and Path(n523_fasta).exists():
        seq = _read_fasta_seq(Path(n523_fasta))
    elif msa_json is not None and Path(msa_json).exists():
        seq = p1._extract_subseq_from_msa(Path(msa_json), N523_LO, N523_HI)
    else:
        raise FileNotFoundError("N523 sequence requires --msa-json or --n523-fasta")

    if len(seq) != (N523_HI - N523_LO + 1):
        raise ValueError(f"Expected 101-aa N523 window, got {len(seq)} aa")
    if seq[N523_POS - 1] != "N":
        raise ValueError(f"Expected residue {N523_POS} of N523 window to be 'N', got {seq[N523_POS - 1]!r}")
    return seq


def _stereo_failure_reasons(stereo: Mapping[str, Any]) -> str:
    """Format exact sub-failure details from `gb.check_glycan_stereochemistry` when stereo fails."""
    if int(stereo.get("glyco_stereo_ok") or 0) == 1:
        return ""
    reasons = [str(x) for x in (stereo.get("reasons") or []) if str(x).strip()]
    if reasons:
        return ";".join(reasons)
    sub_flags: list[str] = []
    for k in ("n_sugars_ok", "o1_leak_ok", "angle_ok", "cp_pucker_ok", "anomer_ok", "bonds_ok"):
        if k in stereo and not bool(stereo[k]):
            sub_flags.append(f"{k}=False")
    return ";".join(sub_flags) if sub_flags else "unknown_stereo_fail"


# ---------------- Stage 1: Wave 7 Seed Loading & 3-State `af3_hall` ----------------
def load_wave8_seeds(wave7_master_tsv: Path = Path(DEFAULT_WAVE7_MASTER)) -> list[dict[str, Any]]:
    """Load the 4 proven Wave 7 leads, enforcing `0 C / 0 P / 0 N-X-S/T` and `holo_struct` ref_cif."""
    tsv_p = Path(wave7_master_tsv)
    if not tsv_p.exists():
        raise FileNotFoundError(f"Missing Wave 7 master TSV: {tsv_p}")
    rows = gb.read_tsv(tsv_p)
    by_id = {str(r.get("design_id") or "").strip(): r for r in rows}

    seeds: list[dict[str, Any]] = []
    for seed_id, w7_id, arm, mut_method in WAVE8_SEED_SPECS:
        row = by_id.get(w7_id)
        if row is None:
            raise ValueError(f"Required Wave 7 lead {w7_id!r} missing from {tsv_p}")
        seq = str(row.get("sequence") or "").strip().upper()
        if not seq:
            raise ValueError(f"Empty sequence for Wave 7 lead {w7_id!r} in {tsv_p}")
        cys = seq.count("C")
        pro = seq.count("P")
        seq_cnt = len(gb.SEQUON_LOOKAHEAD_RE.findall(seq))
        if cys != 0 or pro != 0 or seq_cnt != 0:
            raise ValueError(
                f"Seed {w7_id} violates 0 Cys / 0 Pro / 0 sequon: C={cys}, P={pro}, seq={seq_cnt}"
            )
        holo_struct = str(row.get("holo_struct") or "").strip()
        seeds.append(
            {
                "seed_id": seed_id,
                "source_design_id": w7_id,
                "source_backbone": str(row.get("source_backbone") or "w2a_bb02"),
                "arm": arm,
                "mutation_method": mut_method,
                "mutation_rate": "2-1",
                "binder_len": len(seq),
                "sequence": seq,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "ref_cif": holo_struct,
                "holo_struct": holo_struct,
            }
        )
    return seeds


def build_wave8_stage1_config(
    seed_row: Mapping[str, Any],
    *,
    stage1_dir: Path,
    arm2_fasta: Path,
    n523_seq: str,
    msa_json: Path | None,
    steps: int = 90,
    seed: int = 0,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    mpnn_dir: str = DEFAULT_MPNN_DIR,
    mpnn_python: str = DEFAULT_MPNN_PY,
    mpnn_checkpoint: str = DEFAULT_LIG_MPNN_CKPT,
) -> dict[str, Any]:
    """Construct exact Wave 8 3-state `af3_hall` config dict for one Wave 7 lead."""
    from af3_hall.config import load_config

    sid = str(seed_row["seed_id"]).strip()
    arm_name = str(seed_row["arm"]).strip()
    mut_method = str(seed_row["mutation_method"]).strip()
    mut_rate = str(seed_row.get("mutation_rate") or "2-1").strip()
    b_seq = str(seed_row["sequence"]).strip().upper()
    if b_seq.count("C") != 0 or b_seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(b_seq):
        raise ValueError(f"Wave 8 seed {sid} violates 0 C / 0 P / 0 sequon")

    ref_raw = str(seed_row.get("ref_cif") or seed_row.get("holo_struct") or "").strip()
    ref_cif = ref_raw if (ref_raw and Path(ref_raw).exists()) else None
    msa_opt = str(msa_json) if (msa_json is not None and Path(msa_json).exists()) else None

    job_id = f"{sid}_{arm_name}"
    traj_dir = stage1_dir / "trajectories" / arm_name / sid
    cfg = load_config(None)
    cfg.update(
        {
            "name": f"wave8_{job_id}",
            "job": job_id,
            "out_dir": str(traj_dir),
            "log_dir": str(traj_dir),
            "tmp_root": tmp_root,
            "jax_cache_dir": jax_cache_dir,
            "arm": arm_name,
            "hotspot_mode": "ARM2_A3G3F_3STATE_N523",
            "source_backbone": str(seed_row.get("source_backbone") or "w2a_bb02"),
            "target_fasta": str(arm2_fasta),
            "target_chain": "A",
            "target_n_pos": ARM2_N624_POS,
            "target_n624_1based": ARM2_N624_POS,
            "glycoform": "A3G3F",
            "include_bare": True,
            "decoy_n523_seq": str(n523_seq).strip().upper(),
            "decoy_n523_n_pos": N523_POS,
            "decoy_n523_glycoform": "A3G3F",
            "target_msa_json": msa_opt,
            "binder_seq": b_seq,
            "ref_cif": ref_cif,
            "align_res_range": list(ARM2_S4_RANGE),
            "sushi4_res_range": list(ARM2_S4_RANGE),
            "ctld_res_range": list(ARM2_CTLD_RANGE),
            "ctld_clash_ref_cif": None,
            "ctld_clash_weight": 0.0,
            "w_arm2_ctld": 0.05,
            "w_arm2_ctld_trigger": 0.25,
            "backend": "in_memory",
            "num_recycles": 3,
            "num_diffusion_samples": 1,
            "flash_attention": "triton",
            "buckets": list(WAVE8_BUCKETS),
            "seed": int(seed),
            "steps": int(steps),
            "proposals_per_step": 1,
            "T_init": 0.02,
            "half_life": 45.0,
            "temp_schedule": "exp",
            "margin": 0.0,
            "mutation_rate": mut_rate,
            "mutation_method": mut_method,
            "blosum_temp": 1.0,
            "wf_cap_frac": 0.12,
            "mpnn_dir": mpnn_dir,
            "mpnn_python": mpnn_python,
            "mpnn_checkpoint": mpnn_checkpoint,
            "mpnn_refresh_interval": 5,
            "mpnn_temp": 0.3,
            "mask_mode": "interface",
            "mask_states": ["glyco"],
            "interface_dist": 6.5,
            "p_nonint": 0.10,
            "mask_refresh_interval": 15,
            "lazy_bare_interval": 5,
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "allow_init_forbidden": False,
            "save_accepted_cifs": True,
            "losses": "glyco_delta",
            "loss_weights": "1.0",
            "w1_ipsae_glyco": 2.8,
            "w2_delta_iptm": 1.2,
            "w3_delta_ipsae": 1.8,
            "w4_hbonds_glycan": 0.05,
            "w5_rmsd_core": 0.05,
            "w_glycan_contacts": 0.25,
            "w_nonstem_sugars": 0.25,
            "w_ch_pi": 0.25,
            "w_binder_plddt": 0.40,
            "w_stereo_penalty": 0.0,
            "w_rg_penalty": 0.50,
            "w_excess_sushi4": 0.03,
            "sushi4_max_contacts": 16,
            "w_decoy_n523": 2.5,
            "decoy_n523_floor": 0.20,
            "w_forbidden_aa": 0.0,
            "export_mc2_tsv": str(traj_dir / "mc2_candidates.tsv"),
        }
    )
    return cfg


def harvest_wave8_checkpoints(
    traj_records: Sequence[Mapping[str, Any]],
    *,
    max_per_traj: int = 3,
    min_hamming: int = 4,
    max_total: int = 12,
    decoy_n523_cutoff: float = 0.35,
) -> list[dict[str, Any]]:
    """Harvest `<= 12` direct checkpoints (`max_per_traj=3`, `min_hamming=4`).

    Requires `0/0/0` hygiene, `bare_evaluated == True`, `decoy_n523_evaluated == True`,
    and `arm2_ctld_contacts == 0`, prioritizing `iptm_decoy_n523 <= 0.35` then
    descending `stage1_J` (falling back to highest `stage1_J` clean checkpoint if
    fewer than `max_per_traj` meet `<= 0.35`).
    """
    from af3_hall.proposals import cp_count, sequon_count

    harvested: list[dict[str, Any]] = []
    for trec in traj_records:
        arm = str(trec["arm"])
        sid = str(trec["seed_id"])
        src_bb = str(trec.get("source_backbone") or "w2a_bb02")
        rdir = Path(str(trec["run_dir"]))

        pool: list[dict[str, Any]] = []

        bc_sum_p = rdir / "best_clean_summary.json"
        if bc_sum_p.exists():
            bs = json.loads(bc_sum_p.read_text(encoding="utf-8"))
            seq = str(bs.get("best_sequence") or "").strip().upper()
            m = bs.get("best_metrics") or {}
            bare_ok = bool(bs.get("bare_evaluated", m.get("bare_evaluated", False)))
            dec_ok = bool(bs.get("decoy_n523_evaluated", m.get("decoy_n523_evaluated", False)))
            ctld_c = int(bs.get("arm2_ctld_contacts", m.get("arm2_ctld_contacts", 0)))
            cif_p = Path(str((bs.get("best_cifs") or {}).get("glyco") or (rdir / "best_clean_glyco.cif")))
            if (
                seq
                and cp_count(seq) == 0
                and sequon_count(seq) == 0
                and bare_ok
                and dec_ok
                and ctld_c == 0
                and cif_p.exists()
            ):
                pool.append(
                    {
                        "step": -1,
                        "source": "best_clean",
                        "sequence": seq,
                        "stage1_J": float(bs.get("best_J", m.get("J", 0.0))),
                        "stage1_ipsae_min_glyco": float(m.get("ipsae_min_glyco", 0.0)),
                        "stage1_iptm_glyco": float(m.get("iptm_glyco", 0.0)),
                        "stage1_iptm_bare": float(m.get("iptm_bare", 0.0)),
                        "stage1_delta_iptm": float(m.get("delta_iptm", 0.0)),
                        "stage1_iptm_decoy_n523": float(bs.get("iptm_decoy_n523", m.get("iptm_decoy_n523", 0.0))),
                        "stage1_nonstem_sugars_hit": int(m.get("nonstem_sugars_hit", 0)),
                        "stage1_ch_pi_contacts": int(m.get("ch_pi_contacts", 0)),
                        "stage1_glycan_contacts_45": int(m.get("glycan_contacts_45", 0)),
                        "stage1_arm2_ctld_contacts": ctld_c,
                        "stage1_binder_plddt": float(m.get("binder_plddt", 0.0)),
                        "bare_evaluated": True,
                        "decoy_n523_evaluated": True,
                        "stage1_cif": str(cif_p),
                    }
                )

        steps_p = rdir / "steps.jsonl"
        fallback_cif = rdir / "best_clean_glyco.cif"
        if not fallback_cif.exists():
            fallback_cif = rdir / "cur_glyco.cif"
        if steps_p.exists():
            for raw in steps_p.read_text(encoding="utf-8").splitlines():
                ln = raw.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                if not bool(rec.get("accepted", False)):
                    continue
                if not bool(rec.get("bare_evaluated", False)):
                    continue
                if not bool(rec.get("decoy_n523_evaluated", False)):
                    continue
                ctld_c = int(rec.get("arm2_ctld_contacts", 0))
                if ctld_c != 0:
                    continue
                seq = str(rec.get("sequence") or "").strip().upper()
                if not seq or cp_count(seq) != 0 or sequon_count(seq) != 0:
                    continue
                cif_raw = str(rec.get("glyco_cif") or "").strip()
                cif_p = Path(cif_raw) if (cif_raw and Path(cif_raw).exists()) else fallback_cif
                if not cif_p.exists():
                    continue
                pool.append(
                    {
                        "step": int(rec.get("step", 0)),
                        "source": f"step{int(rec.get('step', 0))}",
                        "sequence": seq,
                        "stage1_J": float(rec.get("J", 0.0)),
                        "stage1_ipsae_min_glyco": float(rec.get("ipsae_min_glyco", 0.0)),
                        "stage1_iptm_glyco": float(rec.get("iptm_glyco", 0.0)),
                        "stage1_iptm_bare": float(rec.get("iptm_bare", 0.0)),
                        "stage1_delta_iptm": float(rec.get("delta_iptm", 0.0)),
                        "stage1_iptm_decoy_n523": float(rec.get("iptm_decoy_n523", 0.0)),
                        "stage1_nonstem_sugars_hit": int(rec.get("nonstem_sugars_hit", 0)),
                        "stage1_ch_pi_contacts": int(rec.get("ch_pi_contacts", 0)),
                        "stage1_glycan_contacts_45": int(rec.get("glycan_contacts_45", 0)),
                        "stage1_arm2_ctld_contacts": ctld_c,
                        "stage1_binder_plddt": float(rec.get("binder_plddt", 0.0)),
                        "bare_evaluated": True,
                        "decoy_n523_evaluated": True,
                        "stage1_cif": str(cif_p),
                    }
                )

        best_by_seq: dict[str, dict[str, Any]] = {}
        for item in pool:
            s = item["sequence"]
            prev = best_by_seq.get(s)
            item_key = (
                int(float(item["stage1_iptm_decoy_n523"]) <= decoy_n523_cutoff),
                float(item["stage1_J"]),
                int(item["source"] == "best_clean"),
            )
            if prev is None:
                best_by_seq[s] = item
            else:
                prev_key = (
                    int(float(prev["stage1_iptm_decoy_n523"]) <= decoy_n523_cutoff),
                    float(prev["stage1_J"]),
                    int(prev["source"] == "best_clean"),
                )
                if item_key > prev_key:
                    best_by_seq[s] = item

        ordered = sorted(
            best_by_seq.values(),
            key=lambda x: (
                int(float(x["stage1_iptm_decoy_n523"]) <= decoy_n523_cutoff),
                float(x["stage1_J"]),
                int(x["source"] == "best_clean"),
            ),
            reverse=True,
        )
        picked_traj: list[dict[str, Any]] = []
        for item in ordered:
            if any(_hamming_distance(item["sequence"], p["sequence"]) < int(min_hamming) for p in picked_traj):
                continue
            rank_i = len(picked_traj) + 1
            ckpt_id = f"{sid}_{arm}_c{rank_i}"
            picked_traj.append(
                {
                    "checkpoint_id": ckpt_id,
                    "seed_id": sid,
                    "source_backbone": src_bb,
                    "arm": arm,
                    "ckpt_rank": rank_i,
                    "ckpt_source": item["source"],
                    "sequence": item["sequence"],
                    "cys_cnt": 0,
                    "pro_cnt": 0,
                    "sequon_cnt": 0,
                    "bare_evaluated": 1,
                    "decoy_n523_evaluated": 1,
                    "stage1_arm2_ctld_contacts": int(item["stage1_arm2_ctld_contacts"]),
                    "stage1_J": f"{float(item['stage1_J']):.4f}",
                    "stage1_ipsae_min_glyco": f"{float(item['stage1_ipsae_min_glyco']):.4f}",
                    "stage1_iptm_glyco": f"{float(item['stage1_iptm_glyco']):.4f}",
                    "stage1_iptm_bare": f"{float(item['stage1_iptm_bare']):.4f}",
                    "stage1_delta_iptm": f"{float(item['stage1_delta_iptm']):.4f}",
                    "stage1_iptm_decoy_n523": f"{float(item['stage1_iptm_decoy_n523']):.4f}",
                    "stage1_nonstem_sugars_hit": int(item["stage1_nonstem_sugars_hit"]),
                    "stage1_ch_pi_contacts": int(item["stage1_ch_pi_contacts"]),
                    "stage1_glycan_contacts_45": int(item["stage1_glycan_contacts_45"]),
                    "stage1_binder_plddt": f"{float(item['stage1_binder_plddt']):.4f}",
                    "stage1_cif": item["stage1_cif"],
                    "traj_dir": str(rdir),
                }
            )
            if len(picked_traj) >= int(max_per_traj):
                break
        harvested.extend(picked_traj)

    if max_total > 0 and len(harvested) > int(max_total):
        harvested.sort(
            key=lambda x: (
                int(float(x["stage1_iptm_decoy_n523"]) <= decoy_n523_cutoff),
                float(x["stage1_J"]),
            ),
            reverse=True,
        )
        harvested = harvested[: int(max_total)]
    return harvested


def run_stage1_3state_af3hall(
    *,
    run: Path,
    out_dir: Path,
    wave7_master_tsv: Path = Path(DEFAULT_WAVE7_MASTER),
    msa_json: Path | None = Path(DEFAULT_MSA_JSON),
    arm2_fasta: str = "",
    n523_fasta: str = "",
    steps: int = 90,
    max_per_traj: int = 3,
    min_hamming: int = 4,
    base_seed: int = 0,
    tmp_root: str = DEFAULT_TMP_ROOT,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, Any]:
    """Run all 4 Wave 8 3-state `af3_hall` trajectories sharing ONE persistent `AF3HotRunner`."""
    from af3_hall import mcmc as hall_mcmc
    from af3_hall import predictor as hall_pred

    out_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = load_wave8_seeds(wave7_master_tsv)
    gb.write_tsv(out_dir / "stage1_seeds.tsv", seed_rows)

    arm2_fa_p, _ = _ensure_arm2_fasta(run, out_dir, arm2_fasta)
    n523_seq = _resolve_n523_seq(msa_json, n523_fasta=n523_fasta)

    stage1_dir = out_dir / "stage1"
    markers_dir = stage1_dir / "markers"
    markers_dir.mkdir(parents=True, exist_ok=True)

    all_cfgs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for s_idx, srow in enumerate(seed_rows):
        cfg = build_wave8_stage1_config(
            srow,
            stage1_dir=stage1_dir,
            arm2_fasta=arm2_fa_p,
            n523_seq=n523_seq,
            msa_json=msa_json,
            steps=steps,
            seed=int(base_seed) + s_idx * 10,
            tmp_root=tmp_root,
            jax_cache_dir=jax_cache_dir,
        )
        all_cfgs.append((srow, cfg))

    shared_runner = runner
    need_run = any(
        not (
            (markers_dir / f".done_traj_{cfg['arm']}_{srow['seed_id']}").exists()
            and (Path(cfg["out_dir"]) / "best_summary.json").exists()
        )
        for srow, cfg in all_cfgs
    )
    if need_run and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=WAVE8_BUCKETS,
        )

    traj_records: list[dict[str, Any]] = []
    for srow, cfg in all_cfgs:
        sid = str(srow["seed_id"])
        arm = str(cfg["arm"])
        rdir = Path(cfg["out_dir"])
        marker = markers_dir / f".done_traj_{arm}_{sid}"
        t0 = time.time()
        if marker.exists() and (rdir / "best_summary.json").exists():
            LOG.info("Stage 1 SKIP %s_%s (%s exists)", arm, sid, marker.name)
            wall_s = 0.0
        else:
            hall_mcmc.run(cfg, runner=shared_runner)
            wall_s = time.time() - t0
            marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8")

        bs = json.loads((rdir / "best_summary.json").read_text(encoding="utf-8"))
        bc_seq = bs.get("best_clean_sequence")
        bm = bs.get("best_clean_metrics") or bs.get("best_metrics") or {}
        traj_records.append(
            {
                "arm": arm,
                "seed_id": sid,
                "source_backbone": str(srow.get("source_backbone") or "w2a_bb02"),
                "run_dir": str(rdir),
                "has_clean": int(bool(bc_seq)),
                "best_J": round(float(bs.get("best_clean_J") if bc_seq else bs.get("best_J", 0.0)), 4),
                "ipsae_min_glyco": round(float(bm.get("ipsae_min_glyco", 0.0)), 4),
                "iptm_glyco": round(float(bm.get("iptm_glyco", 0.0)), 4),
                "delta_iptm": round(float(bm.get("delta_iptm", 0.0)), 4),
                "iptm_decoy_n523": round(float(bm.get("iptm_decoy_n523", 0.0)), 4),
                "nonstem_sugars_hit": int(bm.get("nonstem_sugars_hit", 0)),
                "ch_pi_contacts": int(bm.get("ch_pi_contacts", 0)),
                "arm2_ctld_contacts": int(bm.get("arm2_ctld_contacts", 0)),
                "wall_s": round(wall_s, 2),
            }
        )

    candidates = harvest_wave8_checkpoints(
        traj_records, max_per_traj=max_per_traj, min_hamming=min_hamming, max_total=12
    )
    cand_cols = [
        "checkpoint_id", "seed_id", "source_backbone", "arm", "ckpt_rank", "ckpt_source",
        "sequence", "cys_cnt", "pro_cnt", "sequon_cnt", "bare_evaluated", "decoy_n523_evaluated",
        "stage1_arm2_ctld_contacts", "stage1_J", "stage1_ipsae_min_glyco",
        "stage1_iptm_glyco", "stage1_iptm_bare", "stage1_delta_iptm", "stage1_iptm_decoy_n523",
        "stage1_nonstem_sugars_hit", "stage1_ch_pi_contacts", "stage1_glycan_contacts_45",
        "stage1_binder_plddt", "stage1_cif", "traj_dir",
    ]
    gb.write_tsv(stage1_dir / "stage1_candidates.tsv", candidates, cand_cols if not candidates else None)

    arm_rows: list[dict[str, Any]] = []
    for arm in WAVE8_ARMS:
        sub = [t for t in traj_records if t["arm"] == arm]
        if not sub:
            continue
        n = len(sub)
        arm_rows.append(
            {
                "arm": arm,
                "n_trajectories": n,
                "n_clean": sum(int(t["has_clean"]) for t in sub),
                "n_harvested": sum(1 for c in candidates if c["arm"] == arm),
                "mean_best_J": round(sum(float(t["best_J"]) for t in sub) / n, 4),
                "mean_iptm_glyco": round(sum(float(t["iptm_glyco"]) for t in sub) / n, 4),
                "mean_ipsae_min_glyco": round(sum(float(t["ipsae_min_glyco"]) for t in sub) / n, 4),
                "mean_delta_iptm": round(sum(float(t["delta_iptm"]) for t in sub) / n, 4),
                "mean_iptm_decoy_n523": round(sum(float(t["iptm_decoy_n523"]) for t in sub) / n, 4),
                "mean_nonstem_sugars_hit": round(sum(int(t["nonstem_sugars_hit"]) for t in sub) / n, 2),
                "mean_ch_pi_contacts": round(sum(int(t["ch_pi_contacts"]) for t in sub) / n, 2),
                "mean_arm2_ctld_contacts": round(sum(int(t["arm2_ctld_contacts"]) for t in sub) / n, 2),
                "total_wall_s": round(sum(float(t["wall_s"]) for t in sub), 2),
            }
        )
    gb.write_tsv(stage1_dir / "stage1_arm_summary.tsv", arm_rows)
    return {
        "n_trajectories": len(traj_records),
        "n_candidates": len(candidates),
        "arms": arm_rows,
    }


def cmd_stage1_3state_af3hall(args: argparse.Namespace) -> int:
    res = run_stage1_3state_af3hall(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        wave7_master_tsv=Path(args.wave7_master),
        msa_json=Path(args.msa_json) if args.msa_json else None,
        arm2_fasta=str(args.arm2_fasta or ""),
        n523_fasta=str(args.n523_fasta or ""),
        steps=int(args.steps),
        max_per_traj=int(args.max_per_traj),
        min_hamming=int(args.min_hamming),
        base_seed=int(args.seed),
        tmp_root=args.tmp_root,
        jax_cache_dir=args.jax_cache_dir,
    )
    LOG.info("stage1_3state_af3hall DONE: %s", res)
    return 0


# ---------------- Stage 2A: Direct Variants -> arm2 (A3G3F, bare) + N523+A3G3F + ReGlyco ----------------
def cmd_stage2a_prep(args: argparse.Namespace) -> int:
    """Prepare direct Stage-1 checkpoints (no SolubleMPNN) + Stage-2A AF3 JSONs (`arm2+A3G3F`, `arm2+bare`, `N523+A3G3F`)."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"
    s2_dir.mkdir(parents=True, exist_ok=True)

    _, arm2_seq = _ensure_arm2_fasta(run, out_dir, str(getattr(args, "arm2_fasta", "") or ""))
    msa_json = Path(args.msa_json) if getattr(args, "msa_json", "") else None
    msa_opt = msa_json if (msa_json is not None and msa_json.exists()) else None
    n523_seq = _resolve_n523_seq(msa_opt, n523_fasta=str(getattr(args, "n523_fasta", "") or ""))
    cands = gb.read_tsv(out_dir / "stage1" / "stage1_candidates.tsv")

    pdbs_dir = s2_dir / "pdbs"
    s4_dir = s2_dir / "s4_design_pdbs"
    design_rows: list[dict[str, Any]] = []
    for crow in cands:
        cid = str(crow["checkpoint_id"])
        arm = str(crow["arm"])
        sid = str(crow["seed_id"])
        src_bb = str(crow.get("source_backbone") or "w2a_bb02")
        cif_path = Path(str(crow["stage1_cif"]))
        if not cif_path.exists():
            LOG.warning("stage2a_prep skipping %s: missing %s", cid, cif_path)
            continue

        direct_seq = str(crow["sequence"]).strip().upper()
        if direct_seq.count("C") != 0 or direct_seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(direct_seq):
            raise ValueError(f"stage2a_prep dirty checkpoint {cid}: {direct_seq}")

        pdb_path = pdbs_dir / f"{cid}.pdb"
        s4_pdb_path = s4_dir / f"{cid}.pdb"
        _, bnd_len = w6._write_s4neck_complex_pdb(cif_path, pdb_path, s4_crop_pdb=s4_pdb_path)
        v_dir = gb.validate_glyco_binder_seq(direct_seq, "ligandmpnn")

        design_rows.append(
            {
                "campaign_id": "N624-G01",
                "cycle": "wave8_arm2_3state",
                "arm": arm,
                "seed_id": sid,
                "checkpoint_id": cid,
                "target_glycoform": "A3G3F",
                "source_backbone": src_bb,
                "binder_len": bnd_len,
                "design_struct": str(s4_pdb_path),
                "complex_pdb": str(pdb_path),
                "stage1_J": crow.get("stage1_J", ""),
                "stage1_ipsae_min_glyco": crow.get("stage1_ipsae_min_glyco", ""),
                "stage1_iptm_glyco": crow.get("stage1_iptm_glyco", ""),
                "stage1_delta_iptm": crow.get("stage1_delta_iptm", ""),
                "stage1_iptm_decoy_n523": crow.get("stage1_iptm_decoy_n523", ""),
                "stage1_nonstem_sugars_hit": crow.get("stage1_nonstem_sugars_hit", ""),
                "stage1_ch_pi_contacts": crow.get("stage1_ch_pi_contacts", ""),
                "stage1_glycan_contacts_45": crow.get("stage1_glycan_contacts_45", ""),
                "stage1_arm2_ctld_contacts": crow.get("stage1_arm2_ctld_contacts", ""),
                "design_id": f"{cid}_direct",
                "sequence_track": "af3_hall",
                "variant_type": "direct",
                "sequence": direct_seq,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "max_hydropatch": int(v_dir.get("max_hydropatch", 0)),
                "mpnn_mode": "direct_af3hall",
            }
        )

    s2_cols = [
        "campaign_id", "cycle", "arm", "seed_id", "checkpoint_id", "target_glycoform",
        "source_backbone", "binder_len", "design_struct", "complex_pdb",
        "stage1_J", "stage1_ipsae_min_glyco", "stage1_iptm_glyco", "stage1_delta_iptm",
        "stage1_iptm_decoy_n523", "stage1_nonstem_sugars_hit", "stage1_ch_pi_contacts",
        "stage1_glycan_contacts_45", "stage1_arm2_ctld_contacts",
        "design_id", "sequence_track", "variant_type", "sequence",
        "cys_cnt", "pro_cnt", "sequon_cnt", "max_hydropatch", "mpnn_mode",
    ]
    gb.write_tsv(s2_dir / "stage2a_designs.tsv", design_rows, s2_cols if not design_rows else None)

    a3g3f_in = s2_dir / "af3_a3g3f_in"
    bare_in = s2_dir / "af3_bare_in"
    n523_in = s2_dir / "af3_n523_in"
    for d in (a3g3f_in, bare_in, n523_in):
        d.mkdir(parents=True, exist_ok=True)

    for r in design_rows:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()
        (a3g3f_in / f"{did_lo}.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=did_lo,
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform="A3G3F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        (bare_in / f"{did_lo}_bare.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=f"{did_lo}_bare",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform=None,
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )
        j_n523 = f"{did_lo}_decoy_n523"
        (n523_in / f"{j_n523}.json").write_text(
            json.dumps(
                gb.build_af3_glyco_json(
                    name=j_n523,
                    target_seq=n523_seq,
                    target_n624_1based=N523_POS,
                    glycoform="A3G3F",
                    binder_seq=b_seq,
                    target_msa_json=msa_opt,
                    seed=1,
                )
            ),
            encoding="utf-8",
        )

    LOG.info("stage2a_prep prepared %d direct designs -> %s", len(design_rows), s2_dir / "stage2a_designs.tsv")
    return 0


def _run_af3_json_batches(
    pairs: Sequence[tuple[str, Path, Path]],
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run AF3 across multiple `(tag, in_dir, out_dir)` JSON directories sharing ONE hot runner."""
    from af3_hall import predictor as hall_pred

    pending: list[tuple[str, Path, Path]] = []
    counts: dict[str, int] = {tag: 0 for tag, _, _ in pairs}
    for tag, in_dir, out_dir in pairs:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not in_dir.exists():
            continue
        for jp in sorted(in_dir.glob("*.json")):
            stem = jp.stem
            if (out_dir / stem / f"{stem}_summary_confidences.json").exists():
                continue
            pending.append((tag, jp, out_dir))

    shared_runner = runner
    if pending and shared_runner is None:
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=WAVE8_BUCKETS,
        )

    for tag, jp, out_dir in pending:
        payload = json.loads(jp.read_text(encoding="utf-8"))
        job_name = str(payload.get("name") or jp.stem).lower()
        shared_runner.predict_json(payload, out_dir / job_name, job_name)
        counts[tag] += 1
    return counts


def run_stage2a_af3(
    s2_dir: Path,
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run Stage-2A AF3 (`arm2+A3G3F`, `arm2+bare`, `N523+A3G3F`, `seed=1`) with ONE hot runner."""
    return _run_af3_json_batches(
        (
            ("a3g3f", s2_dir / "af3_a3g3f_in", s2_dir / "af3_a3g3f_out"),
            ("bare", s2_dir / "af3_bare_in", s2_dir / "af3_bare_out"),
            ("n523", s2_dir / "af3_n523_in", s2_dir / "af3_n523_out"),
        ),
        jax_cache_dir=jax_cache_dir,
        runner=runner,
    )


def cmd_stage2a_af3(args: argparse.Namespace) -> int:
    counts = run_stage2a_af3(Path(args.out_dir) / "stage2", jax_cache_dir=args.jax_cache_dir)
    LOG.info("stage2a_af3 DONE: %s", counts)
    return 0


def cmd_stage2a_prep_reglyco(args: argparse.Namespace) -> int:
    s2_dir = Path(args.out_dir) / "stage2"
    designs = gb.read_tsv(s2_dir / "stage2a_designs.tsv")
    n_pdbs = w4._write_arm2_reglyco_pdbs_w4(designs, s2_dir / "af3_a3g3f_out", s2_dir / "reglyco_pdbs")
    LOG.info("stage2a_prep_reglyco wrote %d arm2 PDBs", n_pdbs)
    return 0


def score_stage2a_designs(s2_dir: Path) -> list[dict[str, Any]]:
    """Score Stage-2A designs on `arm2+A3G3F`, `arm2+bare`, `N523+A3G3F`, and CPU `ReGlyco`."""
    designs = gb.read_tsv(s2_dir / "stage2a_designs.tsv")
    a3_dir = s2_dir / "af3_a3g3f_out"
    bare_dir = s2_dir / "af3_bare_out"
    n523_dir = s2_dir / "af3_n523_out"
    rg_map = w5.parse_reglyco_summary(s2_dir / "reglyco_out" / "scores.tsv")

    scored: list[dict[str, Any]] = []
    for base in designs:
        did = str(base["design_id"])
        did_lo = did.lower()
        seq = str(base["sequence"]).strip().upper()
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"Stage-2A sequence hygiene violation on {did}: {seq}")

        row: dict[str, Any] = dict(base)
        ds_p = Path(str(base["design_struct"])) if base.get("design_struct") else None

        res_a3 = gb.resolve_af3_run_files(a3_dir, did, bare=False)
        a3_ip: float | None = None
        a3_ips: float | None = None
        if res_a3 is not None:
            sc_a3 = w5.score_arm2_a3g3f_complex(
                res_a3[0], res_a3[1], res_a3[2], design_s4_pdb=ds_p, bare=False, glycoform="A3G3F"
            )
            row.update(sc_a3)
            row["holo_struct"] = str(res_a3[2])
            a3_ip = float(sc_a3["arm2_a3g3f_ipTM"])
            a3_ips = float(sc_a3["glyco_ipSAE_total"])
            row["arm2_a3g3f_ipTM_s1"] = f"{a3_ip:.4f}"
            row["glyco_ipSAE_total_s1"] = f"{a3_ips:.4f}"
            row["arm2_ctld_contacts_s1"] = int(sc_a3["arm2_ctld_contacts"])
            row["iptm"] = f"{max(0.0, min(1.0, a3_ip)):.4f}"
            row["ipsae"] = f"{max(0.0, min(1.0, a3_ips)):.4f}"
            pl_val = w6._binder_plddt_from_conf(res_a3[1], binder_chain="B")
            row["plddt"] = f"{max(0.0, min(100.0, pl_val)):.2f}" if pl_val is not None else ""
            a3_atoms = w3.parse_mmcif_heavy_atoms(res_a3[2])
            nonstem_hit, mgf_hit = w6._count_nonstem_sugar_contacts(
                a3_atoms, asn_res_id=ARM2_N624_POS, cutoff=4.5
            )
            row["nonstem_sugars_hit"] = nonstem_hit
            row["nonstem_man_gal_fuc_hit"] = mgf_hit
        else:
            row["iptm"] = ""
            row["ipsae"] = ""
            row["plddt"] = ""
            row["arm2_a3g3f_ipTM_s1"] = ""
            row["glyco_ipSAE_total_s1"] = ""
            row["arm2_ctld_contacts_s1"] = ""

        res_b = gb.resolve_af3_run_files(bare_dir, did, bare=True)
        if res_b is not None:
            sc_b = w5.score_arm2_a3g3f_complex(res_b[0], res_b[1], res_b[2], bare=True)
            b_ip = float(sc_b["arm2_bare_ipTM"])
            b_ips = float(sc_b["arm2_bare_ipSAE"])
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["arm2_bare_ipTM_s1"] = f"{b_ip:.4f}"
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["bare_nc45"] = sc_b["bare_nc45"]
            row["bare_struct"] = str(res_b[2])
            if a3_ip is not None:
                row["delta_vs_bare"] = f"{(a3_ip - b_ip):.4f}"
            if a3_ips is not None:
                row["delta_ipSAE_vs_bare"] = f"{(a3_ips - b_ips):.4f}"
        else:
            for k in (
                "arm2_bare_ipTM", "arm2_bare_ipTM_s1", "arm2_bare_ipSAE",
                "bare_nc45", "delta_vs_bare", "delta_ipSAE_vs_bare",
            ):
                row.setdefault(k, "")

        res_n523 = gb.resolve_af3_run_files(n523_dir, f"{did_lo}_decoy_n523", bare=False) if n523_dir.exists() else None
        if res_n523 is not None:
            ds_523 = json.loads(res_n523[0].read_text(encoding="utf-8"))
            dv_523 = float(gb.extract_af3_chain_iptms(ds_523, bare=False)["glyco_ipTM"])
            row["decoy_n523_iptm"] = f"{dv_523:.4f}"
        else:
            row["decoy_n523_iptm"] = ""

        rg = rg_map.get(did)
        if rg:
            g_c45 = w4._as_int_opt(row.get("glycan_contacts_45")) or 0
            row["reglyco_n_glycans"] = rg["reglyco_n_glycans"]
            row["reglyco_max_block"] = f"{rg['reglyco_max_block']:.4f}"
            row["reglyco_min_block"] = f"{rg['reglyco_min_block']:.4f}"
            row["reglyco_max_frac17"] = f"{rg['reglyco_max_frac17']:.4f}"
            row["reglyco_median_mind"] = f"{rg['reglyco_median_mind']:.4f}"
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(
                rg["reglyco_max_frac17"], g_c45, max_frac17=0.30, min_contacts=8
            )
            row["reglyco_profile"] = rg["reglyco_profile"]
        else:
            for k in (
                "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block",
                "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
            ):
                row.setdefault(k, "")

        scored.append(row)
    return scored


def select_stage2b_finalists(
    stage2a_rows: Sequence[Mapping[str, Any]],
    *,
    max_finalists: int = 6,
) -> list[dict[str, Any]]:
    """Select Top `<= 6` Stage-2B finalists.

    Primary gate: `arm2_ctld_contacts == 0`, `glycan_contacts_45 >= 15`, `delta_vs_bare >= 0.20`,
    `decoy_n523_iptm <= 0.35`, ordered by
    `arm2_a3g3f_ipTM + glyco_ipSAE_total + delta_vs_bare - max(0.0, decoy_n523_iptm - 0.25)`.
    If fewer than `max_finalists` qualify, fall back up to `4` total sorted by lowest
    `decoy_n523_iptm` among `arm2_ctld_contacts == 0` and `delta_vs_bare >= 0.20`.
    """
    passers: list[dict[str, Any]] = []
    fallback_pool: list[dict[str, Any]] = []

    def _rank_score(a3_ip: float, ips: float, d_bare: float, d_n523: float) -> float:
        return a3_ip + ips + d_bare - max(0.0, d_n523 - 0.25)

    for r in stage2a_rows:
        ctld = w4._as_int_opt(r.get("arm2_ctld_contacts"))
        c45 = w4._as_int_opt(r.get("glycan_contacts_45"))
        d_bare = w4._as_float_opt(r.get("delta_vs_bare"))
        a3_ip = w4._as_float_opt(r.get("arm2_a3g3f_ipTM"))
        ips = w4._as_float_opt(r.get("glyco_ipSAE_total")) or 0.0
        d_n523 = w4._as_float_opt(r.get("decoy_n523_iptm"))
        if ctld != 0 or d_bare is None or d_bare < 0.20 or a3_ip is None:
            continue
        rscore = _rank_score(a3_ip, ips, d_bare, d_n523 if d_n523 is not None else 0.0)
        rec = dict(r)
        rec["stage2b_rank_score"] = f"{rscore:.4f}"
        if c45 is not None and c45 >= 15 and d_n523 is not None and d_n523 <= 0.35:
            rec["selection_tier"] = "primary"
            passers.append(rec)
        else:
            rec["selection_tier"] = "fallback"
            fallback_pool.append(rec)

    passers.sort(
        key=lambda x: (
            float(x["stage2b_rank_score"]),
            w4._as_int_opt(x.get("glycan_contacts_45")) or 0,
        ),
        reverse=True,
    )
    selected = passers[: int(max_finalists)]
    if len(selected) < int(max_finalists):
        fb_cap = min(4, int(max_finalists))
        fallback_pool.sort(
            key=lambda x: (
                w4._as_float_opt(x.get("decoy_n523_iptm")) if w4._as_float_opt(x.get("decoy_n523_iptm")) is not None else 9.0,
                -float(x["stage2b_rank_score"]),
            )
        )
        for fb in fallback_pool:
            if len(selected) >= fb_cap:
                break
            selected.append(fb)
    return selected


def cmd_stage2a_select_and_prep_2b(args: argparse.Namespace) -> int:
    """Score Stage 2A, select `Top <= 6` finalists, and prep 3-seed (`s2,s3`), breadth, `N767`, `mono`, `His6`."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"
    _, arm2_seq = _ensure_arm2_fasta(run, out_dir, str(getattr(args, "arm2_fasta", "") or ""))
    msa_json = Path(args.msa_json) if getattr(args, "msa_json", "") else None
    msa_opt = msa_json if (msa_json is not None and msa_json.exists()) else None

    scored = score_stage2a_designs(s2_dir)
    gb.write_tsv(s2_dir / "stage2a_scored.tsv", scored, ["design_id"] if not scored else None)

    finalists = select_stage2b_finalists(scored, max_finalists=int(args.max_finalists))
    fin_cols = list(finalists[0].keys()) if finalists else ["design_id", "sequence", "arm2_a3g3f_ipTM"]
    gb.write_tsv(s2_dir / "stage2b_finalists.tsv", finalists, fin_cols)

    # Resolve N767 decoy window from MSA JSON (or --n767-fasta override)
    n767_seq_tup: tuple[str, int] | None = None
    n767_fa_arg = str(getattr(args, "n767_fasta", "") or "")
    lo767, hi767, n767_uni = mc2.DECOY_SITES["N767"]
    d_npos = n767_uni - lo767 + 1
    if n767_fa_arg and Path(n767_fa_arg).exists():
        dseq = _read_fasta_seq(Path(n767_fa_arg))
        if 1 <= d_npos <= len(dseq) and dseq[d_npos - 1] == "N":
            n767_seq_tup = (dseq, d_npos)
    elif msa_opt is not None:
        dseq = p1._extract_subseq_from_msa(msa_opt, lo767, hi767)
        if 1 <= d_npos <= len(dseq) and dseq[d_npos - 1] == "N":
            n767_seq_tup = (dseq, d_npos)
        else:
            LOG.warning("Skipping decoy N767: pos %d is not N", d_npos)

    a3_s2_in = s2_dir / "af3_a3g3f_s2_in"
    a3_s3_in = s2_dir / "af3_a3g3f_s3_in"
    b_s2_in = s2_dir / "af3_bare_s2_in"
    b_s3_in = s2_dir / "af3_bare_s3_in"
    a1g0f_in = s2_dir / "af3_a1g0f_in"
    a3g0f_in = s2_dir / "af3_a3g0f_in"
    n767_in = s2_dir / "af3_n767_in"
    mono_in = s2_dir / "af3_mono_in"
    histag_in = s2_dir / "af3_histag_in"
    for d in (a3_s2_in, a3_s3_in, b_s2_in, b_s3_in, a1g0f_in, a3g0f_in, n767_in, mono_in, histag_in):
        d.mkdir(parents=True, exist_ok=True)

    for r in finalists:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"]).strip().upper()

        # 1) 3-seed replicates (seed=2 and seed=3) for arm2+A3G3F & arm2+bare
        for seed_val, a3_d, b_d in ((2, a3_s2_in, b_s2_in), (3, a3_s3_in, b_s3_in)):
            j_g = f"{did_lo}_s{seed_val}"
            (a3_d / f"{j_g}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_g,
                        target_seq=arm2_seq,
                        target_n624_1based=ARM2_N624_POS,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=seed_val,
                    )
                ),
                encoding="utf-8",
            )
            j_b = f"{did_lo}_bare_s{seed_val}"
            (b_d / f"{j_b}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_b,
                        target_seq=arm2_seq,
                        target_n624_1based=ARM2_N624_POS,
                        glycoform=None,
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=seed_val,
                    )
                ),
                encoding="utf-8",
            )

        # 2) arm2+A1G0F & arm2+A3G0F specificity contrasts
        for gf, gf_dir in (("A1G0F", a1g0f_in), ("A3G0F", a3g0f_in)):
            j_gf = f"{did_lo}_{gf.lower()}"
            (gf_dir / f"{j_gf}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=j_gf,
                        target_seq=arm2_seq,
                        target_n624_1based=ARM2_N624_POS,
                        glycoform=gf,
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=1,
                    )
                ),
                encoding="utf-8",
            )

        # 3) N767+A3G3F off-target decoy
        if n767_seq_tup is not None:
            dseq, d_npos = n767_seq_tup
            jname = f"{did_lo}_decoy_n767"
            (n767_in / f"{jname}.json").write_text(
                json.dumps(
                    gb.build_af3_glyco_json(
                        name=jname,
                        target_seq=dseq,
                        target_n624_1based=d_npos,
                        glycoform="A3G3F",
                        binder_seq=b_seq,
                        target_msa_json=msa_opt,
                        seed=1,
                    )
                ),
                encoding="utf-8",
            )

        # 4) Monomer self-fold
        jm = {
            "name": f"{did_lo}_mono",
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": b_seq,
                        "unpairedMsa": f">b\n{b_seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            ],
        }
        (mono_in / f"{did_lo}_mono.json").write_text(json.dumps(jm), encoding="utf-8")

        # 5) N-His6 & C-His6 on arm2+A3G3F
        ht_vars = mc2.build_histag_variants(b_seq)
        for tname, info in ht_vars.items():
            if info["seq_ok"]:
                jname = f"{did_lo}_{tname.lower()}"
                (histag_in / f"{jname}.json").write_text(
                    json.dumps(
                        gb.build_af3_glyco_json(
                            name=jname,
                            target_seq=arm2_seq,
                            target_n624_1based=ARM2_N624_POS,
                            glycoform="A3G3F",
                            binder_seq=str(info["sequence"]),
                            target_msa_json=msa_opt,
                            seed=1,
                        )
                    ),
                    encoding="utf-8",
                )

    LOG.info(
        "stage2a_select_and_prep_2b: %d scored -> %d finalists prepped for Stage 2B",
        len(scored), len(finalists),
    )
    return 0


def run_stage2b_af3(
    s2_dir: Path,
    *,
    jax_cache_dir: str = DEFAULT_JAX_CACHE,
    runner: Any | None = None,
) -> dict[str, int]:
    """Run Stage-2B AF3 (3-seed `s2`/`s3`, `A1G0F`, `A3G0F`, `N767`, `mono`, `His6`) with ONE hot runner."""
    return _run_af3_json_batches(
        (
            ("a3g3f_s2", s2_dir / "af3_a3g3f_s2_in", s2_dir / "af3_a3g3f_s2_out"),
            ("a3g3f_s3", s2_dir / "af3_a3g3f_s3_in", s2_dir / "af3_a3g3f_s3_out"),
            ("bare_s2", s2_dir / "af3_bare_s2_in", s2_dir / "af3_bare_s2_out"),
            ("bare_s3", s2_dir / "af3_bare_s3_in", s2_dir / "af3_bare_s3_out"),
            ("a1g0f", s2_dir / "af3_a1g0f_in", s2_dir / "af3_a1g0f_out"),
            ("a3g0f", s2_dir / "af3_a3g0f_in", s2_dir / "af3_a3g0f_out"),
            ("n767", s2_dir / "af3_n767_in", s2_dir / "af3_n767_out"),
            ("mono", s2_dir / "af3_mono_in", s2_dir / "af3_mono_out"),
            ("histag", s2_dir / "af3_histag_in", s2_dir / "af3_histag_out"),
        ),
        jax_cache_dir=jax_cache_dir,
        runner=runner,
    )


def cmd_stage2b_af3(args: argparse.Namespace) -> int:
    counts = run_stage2b_af3(Path(args.out_dir) / "stage2", jax_cache_dir=args.jax_cache_dir)
    LOG.info("stage2b_af3 DONE: %s", counts)
    return 0


# ---------------- Stage 2B Helpers: Python SC Fallback, Full-Enzyme Clash, Chai-1 ----------------
def compute_structure_sc_python(struct_path: Path) -> float | None:
    """Compute Connolly Python SC between non-B (receptor+glycan) and chain B (binder)."""
    try:
        arr = gp.load_structure_any(struct_path)
        side_a = arr[arr.chain_id != "B"]
        side_b = arr[arr.chain_id == "B"]
        return float(gp.compute_sc_python(side_a, side_b)["sc"])
    except Exception:
        pass
    try:
        atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(struct_path))
        side_a = [a for a in atoms if a["chain_id"] != "B"]
        side_b = [a for a in atoms if a["chain_id"] == "B"]
        if not side_a or not side_b:
            return None
        return float(gp.compute_sc_python(side_a, side_b)["sc"])
    except Exception as exc:
        LOG.warning("compute_structure_sc_python failed on %s: %s", struct_path, exc)
        return None


def _chain_residues_and_seq(
    atoms: Sequence[Mapping[str, Any]],
    chain: str = "A",
) -> tuple[list[int], str]:
    """Return sorted residue numbers and 1-letter sequence for protein `ATOM` records on `chain`."""
    res_comp: dict[int, str] = {}
    for a in atoms:
        if str(a.get("group", "ATOM")) != "ATOM" or str(a.get("chain")) != chain:
            continue
        rn = int(a["resnum"])
        if rn not in res_comp:
            res_comp[rn] = str(a["comp"]).strip().upper()
    resnums = sorted(res_comp)
    seq = "".join(w3.AA3_TO_1.get(res_comp[rn], "X") for rn in resnums)
    return resnums, seq


def compute_full_enzyme_clash(
    holo_cif: Path,
    full_bare_cif: Path,
    *,
    arm2_seq: str | None = None,
    s4_res_range: tuple[int, int] = ARM2_S4_RANGE,
    hv_cutoff: float = 2.5,
    ca_cutoff: float = 3.8,
    full_bare_atoms: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Align `arm2` Sushi4 (`139..201`) onto dynamically located Sushi4 in `full_bare` and count steric clashes."""
    holo_atoms = w3.parse_mmcif_heavy_atoms(holo_cif)
    fb_atoms = list(full_bare_atoms) if full_bare_atoms is not None else w3.parse_mmcif_heavy_atoms(full_bare_cif)

    s4_lo, s4_hi = int(s4_res_range[0]), int(s4_res_range[1])
    if arm2_seq and len(arm2_seq) >= s4_hi:
        s4_subseq = arm2_seq[s4_lo - 1 : s4_hi].upper()
    else:
        holo_resnums, holo_a_seq = _chain_residues_and_seq(holo_atoms, chain="A")
        s4_pairs = [(rn, aa) for rn, aa in zip(holo_resnums, holo_a_seq) if s4_lo <= rn <= s4_hi]
        s4_subseq = "".join(aa for _, aa in s4_pairs)
    if len(s4_subseq) != (s4_hi - s4_lo + 1):
        raise ValueError(f"Expected {s4_hi - s4_lo + 1}-aa Sushi4 substring, got {len(s4_subseq)} aa")

    fb_resnums, fb_seq = _chain_residues_and_seq(fb_atoms, chain="A")
    idx = fb_seq.find(s4_subseq)
    if idx < 0:
        raise ValueError(f"Sushi4 substring ({len(s4_subseq)} aa) not found inside full_bare Chain A")

    fb_s4_resnums = fb_resnums[idx : idx + len(s4_subseq)]
    fb_s4_start_res = int(fb_s4_resnums[0])
    fb_s4_set = set(fb_s4_resnums)

    holo_ca_map = {
        int(a["resnum"]): a["xyz"]
        for a in holo_atoms
        if a["group"] == "ATOM" and a["chain"] == "A" and a["atom"] == "CA" and s4_lo <= int(a["resnum"]) <= s4_hi
    }
    fb_ca_map = {
        int(a["resnum"]): a["xyz"]
        for a in fb_atoms
        if a["group"] == "ATOM" and a["chain"] == "A" and a["atom"] == "CA" and int(a["resnum"]) in fb_s4_set
    }

    mob_pts: list[np.ndarray] = []
    tgt_pts: list[np.ndarray] = []
    for offset in range(len(s4_subseq)):
        h_rn = s4_lo + offset
        f_rn = fb_s4_resnums[offset]
        if h_rn in holo_ca_map and f_rn in fb_ca_map:
            mob_pts.append(holo_ca_map[h_rn])
            tgt_pts.append(fb_ca_map[f_rn])
    if len(mob_pts) < 3:
        raise ValueError(f"Insufficient matched Sushi4 CA atoms ({len(mob_pts)}) for Kabsch alignment")

    rot, trans, s4_rmsd = w3.kabsch_align(np.asarray(mob_pts, dtype=np.float64), np.asarray(tgt_pts, dtype=np.float64))

    b_hv = np.asarray(
        [a["xyz"] for a in holo_atoms if a["group"] == "ATOM" and a["chain"] == "B"],
        dtype=np.float64,
    )
    b_ca = np.asarray(
        [a["xyz"] for a in holo_atoms if a["group"] == "ATOM" and a["chain"] == "B" and a["atom"] == "CA"],
        dtype=np.float64,
    )
    if len(b_hv) == 0:
        raise ValueError(f"No Chain B protein atoms in {holo_cif}")

    b_hv_aligned = b_hv @ rot + trans
    b_ca_aligned = (b_ca @ rot + trans) if len(b_ca) else np.zeros((0, 3), dtype=np.float64)

    non_s4_hv = np.asarray(
        [
            a["xyz"]
            for a in fb_atoms
            if a["group"] == "ATOM" and not (a["chain"] == "A" and int(a["resnum"]) in fb_s4_set)
        ],
        dtype=np.float64,
    )
    non_s4_ca = np.asarray(
        [
            a["xyz"]
            for a in fb_atoms
            if a["group"] == "ATOM"
            and a["atom"] == "CA"
            and not (a["chain"] == "A" and int(a["resnum"]) in fb_s4_set)
        ],
        dtype=np.float64,
    )

    hv25 = w3._pair_clash_count(b_hv_aligned, non_s4_hv, cutoff=float(hv_cutoff))
    ca38 = w3._pair_clash_count(b_ca_aligned, non_s4_ca, cutoff=float(ca_cutoff))
    return {
        "full_enzyme_hv25": int(hv25),
        "full_enzyme_ca38": int(ca38),
        "full_enzyme_clash_ok": int(hv25 == 0 and ca38 == 0),
        "full_enzyme_s4_start_res": int(fb_s4_start_res),
        "full_enzyme_s4_rmsd": round(float(s4_rmsd), 4),
    }


def run_stage2b_chai1(
    *,
    run: Path,
    out_dir: Path,
    arm2_fasta: str = "",
    max_chai1: int = 4,
    seed: int = 1,
    run_inference_fn: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Run orthogonal Chai-1 (`arm2+A3G3F` vs `arm2+bare`) on Top `<= 4` Stage-2B finalists."""
    s2_dir = out_dir / "stage2"
    fin_tsv = s2_dir / "stage2b_finalists.tsv"
    if not fin_tsv.exists():
        LOG.info("stage2b_chai1: missing %s; skipping", fin_tsv)
        return []

    finalists = gb.read_tsv(fin_tsv)[: max(0, int(max_chai1))]
    if not finalists:
        LOG.info("stage2b_chai1: 0 finalists; skipping")
        return []

    _, arm2_seq = _ensure_arm2_fasta(run, out_dir, arm2_fasta)
    c_in = s2_dir / "chai1_in"
    c_out = s2_dir / "chai1_out"
    c_in.mkdir(parents=True, exist_ok=True)
    c_out.mkdir(parents=True, exist_ok=True)

    infer_fn = run_inference_fn
    if infer_fn is None:
        try:
            from chai_lab.chai1 import run_inference as infer_fn  # type: ignore[assignment]
        except Exception as exc:
            LOG.warning("stage2b_chai1: chai_lab.chai1 unavailable (%s); recording empty Chai-1 table", exc)
            rows = [
                {
                    "design_id": str(r["design_id"]),
                    "chai1_glyco_ipTM": "",
                    "chai1_bare_ipTM": "",
                    "chai1_delta_ipTM": "",
                    "chai1_error": f"import_error:{exc}",
                }
                for r in finalists
            ]
            gb.write_tsv(s2_dir / "chai1_scores.tsv", rows)
            return rows

    rows: list[dict[str, Any]] = []
    for r in finalists:
        did = str(r["design_id"])
        did_lo = did.lower()
        b_seq = str(r["sequence"]).strip().upper()
        rec: dict[str, Any] = {
            "design_id": did,
            "chai1_glyco_ipTM": "",
            "chai1_bare_ipTM": "",
            "chai1_delta_ipTM": "",
            "chai1_error": "",
        }
        try:
            fa_g = gb.build_chai1_glyco_fasta(arm2_seq, ARM2_N624_POS, "A3G3F", b_seq)
            rst_g = gb.build_chai1_covalent_restraints(ARM2_N624_POS, glycan_chain="C", protein_chain="A")
            fa_b = gb.build_chai1_glyco_fasta(arm2_seq, ARM2_N624_POS, None, b_seq)

            fa_g_p = c_in / f"{did_lo}_glyco.fasta"
            rst_g_p = c_in / f"{did_lo}_glyco_restraints.csv"
            fa_b_p = c_in / f"{did_lo}_bare.fasta"
            fa_g_p.write_text(fa_g, encoding="utf-8")
            rst_g_p.write_text(rst_g, encoding="utf-8")
            fa_b_p.write_text(fa_b, encoding="utf-8")

            out_g = c_out / f"{did_lo}_glyco"
            out_b = c_out / f"{did_lo}_bare"

            for fa_p, rst_p, odir in ((fa_g_p, rst_g_p, out_g), (fa_b_p, None, out_b)):
                if not any(odir.rglob("scores.model_idx_0.npz")) if odir.exists() else True:
                    shutil.rmtree(odir, ignore_errors=True)
                    odir.mkdir(parents=True, exist_ok=True)
                    infer_fn(
                        fasta_file=fa_p,
                        output_dir=odir,
                        use_esm_embeddings=True,
                        use_msa_server=False,
                        use_templates_server=False,
                        constraint_path=rst_p,
                        num_trunk_recycles=3,
                        num_diffn_timesteps=200,
                        num_diffn_samples=1,
                        seed=int(seed),
                        device="cuda:0",
                        low_memory=True,
                    )

            npz_g = next(iter(sorted(out_g.rglob("scores.model_idx_0.npz"))), None)
            npz_b = next(iter(sorted(out_b.rglob("scores.model_idx_0.npz"))), None)
            if npz_g is None or npz_b is None:
                raise FileNotFoundError(f"Missing scores.model_idx_0.npz for {did}")

            g_ip = float(gb.parse_chai1_scores(npz_g, bare=False)["chai1_binder_iptm"])
            b_ip = float(gb.parse_chai1_scores(npz_b, bare=True)["chai1_binder_iptm"])
            rec["chai1_glyco_ipTM"] = f"{g_ip:.4f}"
            rec["chai1_bare_ipTM"] = f"{b_ip:.4f}"
            rec["chai1_delta_ipTM"] = f"{(g_ip - b_ip):.4f}"
        except Exception as exc:
            LOG.warning("stage2b_chai1 failed for %s: %s", did, exc)
            rec["chai1_error"] = str(exc).replace("\t", " ").replace("\n", " ")[:180]
        rows.append(rec)

    gb.write_tsv(s2_dir / "chai1_scores.tsv", rows)
    return rows


def cmd_stage2b_chai1(args: argparse.Namespace) -> int:
    rows = run_stage2b_chai1(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        arm2_fasta=str(getattr(args, "arm2_fasta", "") or ""),
        max_chai1=int(args.max_chai1),
        seed=int(getattr(args, "seed", 1)),
    )
    LOG.info("stage2b_chai1 processed %d finalists", len(rows))
    return 0


# ---------------- Stage 2 Report: 3-Seed Stats, Full-Enzyme Clash, GO/NO-GO & Tier-2 ----------------
def evaluate_wave8_go_nogo(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Wave 8 strict `go_nogo_pass` AND `wave8_tier2_pass` on 3-seed metrics."""
    reasons: list[str] = []
    t2_reasons: list[str] = []

    seq = str(row.get("sequence") or "").strip().upper()
    if not seq or seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
        reasons.append("seq_hygiene_fail")
        t2_reasons.append("seq_hygiene_fail")

    a3_mean = w4._as_float_opt(row.get("arm2_a3g3f_ipTM_mean"))
    if a3_mean is None or a3_mean < 0.60:
        reasons.append("arm2_a3g3f_ipTM_mean<0.60")
    if a3_mean is None or a3_mean < 0.55:
        t2_reasons.append("arm2_a3g3f_ipTM_mean<0.55")

    all_ctld0 = w4._as_int_opt(row.get("all_3seeds_ctld_zero"))
    if all_ctld0 != 1:
        reasons.append("all_3seeds_ctld_zero!=1")
        t2_reasons.append("all_3seeds_ctld_zero!=1")

    d_mean = w4._as_float_opt(row.get("delta_vs_bare_3seed_mean"))
    if d_mean is None or d_mean < 0.35:
        reasons.append("delta_vs_bare_3seed_mean<0.35")
    if d_mean is None or d_mean < 0.25:
        t2_reasons.append("delta_vs_bare_3seed_mean<0.25")

    ips_mean = w4._as_float_opt(row.get("glyco_ipSAE_total_3seed_mean"))
    if ips_mean is None or ips_mean < 0.25:
        reasons.append("glyco_ipSAE_total_3seed_mean<0.25")
    if ips_mean is None or ips_mean < 0.15:
        t2_reasons.append("glyco_ipSAE_total_3seed_mean<0.15")

    for dcol in ("decoy_n523_iptm", "decoy_n767_iptm"):
        dv = w4._as_float_opt(row.get(dcol))
        if dv is None or dv > 0.30:
            reasons.append(f"{dcol}>0.30")
        if dv is None or dv > 0.35:
            t2_reasons.append(f"{dcol}>0.35")

    rg_pass = w4._as_int_opt(row.get("reglyco_pass"))
    if rg_pass != 1:
        reasons.append("reglyco_pass!=1")
        t2_reasons.append("reglyco_pass!=1")

    sc_val = w4._as_float_opt(row.get("sc_python"))
    if sc_val is None or sc_val < 0.65:
        reasons.append("sc_python<0.65")

    ht_pass = w4._as_int_opt(row.get("histag_pass"))
    if ht_pass != 1:
        reasons.append("histag_pass!=1")
        t2_reasons.append("histag_pass!=1")

    fe_ok = w4._as_int_opt(row.get("full_enzyme_clash_ok"))
    if fe_ok != 1:
        reasons.append("full_enzyme_clash_ok!=1")
        t2_reasons.append("full_enzyme_clash_ok!=1")

    puck_post = w4._as_int_opt(row.get("post_relax_ring_pucker_ok"))
    puck_unrel = w4._as_int_opt(row.get("glyco_ring_pucker_ok"))
    if not ((puck_post == 1) or (puck_unrel == 1)):
        reasons.append("ring_pucker_ok!=1")

    return {
        "go_nogo_pass": int(len(reasons) == 0),
        "go_nogo_reasons": reasons,
        "wave8_tier2_pass": int(len(t2_reasons) == 0),
        "wave8_tier2_reasons": t2_reasons,
    }


def cmd_stage2_report(args: argparse.Namespace) -> int:
    """Aggregate Stage 1/2A/2B, 3-seed metrics, SC fallback, full-enzyme clash, Chai-1 -> `wave8_master.tsv`."""
    out_dir = Path(args.out_dir)
    s2_dir = out_dir / "stage2"

    scored_2a = (
        gb.read_tsv(s2_dir / "stage2a_scored.tsv")
        if (s2_dir / "stage2a_scored.tsv").exists()
        else score_stage2a_designs(s2_dir)
    )
    fin_rows = (
        gb.read_tsv(s2_dir / "stage2b_finalists.tsv")
        if (s2_dir / "stage2b_finalists.tsv").exists()
        else []
    )
    fin_ids = {str(r["design_id"]) for r in fin_rows if r.get("design_id")}

    arm2_seq: str | None = None
    arm2_fa_arg = str(getattr(args, "arm2_fasta", "") or "")
    run_arg = str(getattr(args, "run", "") or "")
    if arm2_fa_arg and Path(arm2_fa_arg).exists():
        arm2_seq = _read_fasta_seq(Path(arm2_fa_arg))
    elif run_arg and (Path(run_arg) / "targets" / "arm2_436_650.fasta").exists():
        arm2_seq = _read_fasta_seq(Path(run_arg) / "targets" / "arm2_436_650.fasta")

    fb_cif_raw = str(getattr(args, "full_bare_cif", "") or DEFAULT_FULL_BARE_CIF)
    fb_cif_p = Path(fb_cif_raw) if fb_cif_raw else None
    fb_atoms: list[dict[str, Any]] | None = None
    if fb_cif_p is not None and fb_cif_p.exists():
        fb_atoms = w3.parse_mmcif_heavy_atoms(fb_cif_p)

    a3_s1_dir = s2_dir / "af3_a3g3f_out"
    a3_s2_dir = s2_dir / "af3_a3g3f_s2_out"
    a3_s3_dir = s2_dir / "af3_a3g3f_s3_out"
    b_s1_dir = s2_dir / "af3_bare_out"
    b_s2_dir = s2_dir / "af3_bare_s2_out"
    b_s3_dir = s2_dir / "af3_bare_s3_out"
    a1g0f_dir = s2_dir / "af3_a1g0f_out"
    a3g0f_dir = s2_dir / "af3_a3g0f_out"
    n523_dir = s2_dir / "af3_n523_out"
    n767_dir = s2_dir / "af3_n767_out"
    mono_dir = s2_dir / "af3_mono_out"
    ht_dir = s2_dir / "af3_histag_out"
    rel_dir = s2_dir / "tmol_relaxed"
    rel_map = (
        {r["design_id"]: r for r in gb.read_tsv(s2_dir / "tmol_scored.tsv")}
        if (s2_dir / "tmol_scored.tsv").exists()
        else {}
    )
    chai_map = (
        {r["design_id"]: r for r in gb.read_tsv(s2_dir / "chai1_scores.tsv")}
        if (s2_dir / "chai1_scores.tsv").exists()
        else {}
    )

    master: list[dict[str, Any]] = []
    for base in scored_2a:
        did = str(base["design_id"])
        did_lo = did.lower()
        seq = str(base["sequence"]).strip().upper()
        if seq.count("C") != 0 or seq.count("P") != 0 or gb.SEQUON_LOOKAHEAD_RE.search(seq):
            raise ValueError(f"wave8_master sequence hygiene violation on {did}: {seq}")

        row: dict[str, Any] = dict(base)
        row["is_finalist"] = int(did in fin_ids)
        ds_p = Path(str(base["design_struct"])) if base.get("design_struct") else None

        # 1) 3-seed arm2+A3G3F and arm2+bare stats (s1 from Stage 2A, s2/s3 from Stage 2B)
        a3_seeds: list[float] = []
        ips_seeds: list[float] = []
        ctld_seeds: list[int] = []
        s1_ip = w4._as_float_opt(row.get("arm2_a3g3f_ipTM_s1") or row.get("arm2_a3g3f_ipTM"))
        s1_ips = w4._as_float_opt(row.get("glyco_ipSAE_total_s1") or row.get("glyco_ipSAE_total"))
        s1_ctld = w4._as_int_opt(row.get("arm2_ctld_contacts_s1") or row.get("arm2_ctld_contacts"))
        if s1_ip is not None:
            row["arm2_a3g3f_ipTM_s1"] = f"{s1_ip:.4f}"
            a3_seeds.append(s1_ip)
        if s1_ips is not None:
            row["glyco_ipSAE_total_s1"] = f"{s1_ips:.4f}"
            ips_seeds.append(s1_ips)
        if s1_ctld is not None:
            row["arm2_ctld_contacts_s1"] = int(s1_ctld)
            ctld_seeds.append(int(s1_ctld))

        for s_tag, s_dir in (("s2", a3_s2_dir), ("s3", a3_s3_dir)):
            res_sx = gb.resolve_af3_run_files(s_dir, f"{did_lo}_{s_tag}", bare=False) if s_dir.exists() else None
            if res_sx is not None:
                sc_sx = w5.score_arm2_a3g3f_complex(
                    res_sx[0], res_sx[1], res_sx[2], design_s4_pdb=ds_p, bare=False, glycoform="A3G3F"
                )
                ip_sx = float(sc_sx["arm2_a3g3f_ipTM"])
                ips_sx = float(sc_sx["glyco_ipSAE_total"])
                ctld_sx = int(sc_sx["arm2_ctld_contacts"])
                row[f"arm2_a3g3f_ipTM_{s_tag}"] = f"{ip_sx:.4f}"
                row[f"glyco_ipSAE_total_{s_tag}"] = f"{ips_sx:.4f}"
                row[f"arm2_ctld_contacts_{s_tag}"] = ctld_sx
                a3_seeds.append(ip_sx)
                ips_seeds.append(ips_sx)
                ctld_seeds.append(ctld_sx)
            else:
                row[f"arm2_a3g3f_ipTM_{s_tag}"] = ""
                row[f"glyco_ipSAE_total_{s_tag}"] = ""
                row[f"arm2_ctld_contacts_{s_tag}"] = ""

        bare_seeds: list[float] = []
        b1_ip = w4._as_float_opt(row.get("arm2_bare_ipTM_s1") or row.get("arm2_bare_ipTM"))
        if b1_ip is not None:
            row["arm2_bare_ipTM_s1"] = f"{b1_ip:.4f}"
            bare_seeds.append(b1_ip)
        for s_tag, s_dir in (("s2", b_s2_dir), ("s3", b_s3_dir)):
            res_bx = gb.resolve_af3_run_files(s_dir, f"{did_lo}_bare_{s_tag}", bare=False) if s_dir.exists() else None
            if res_bx is not None:
                sc_bx = w5.score_arm2_a3g3f_complex(res_bx[0], res_bx[1], res_bx[2], bare=True)
                ip_bx = float(sc_bx["arm2_bare_ipTM"])
                row[f"arm2_bare_ipTM_{s_tag}"] = f"{ip_bx:.4f}"
                bare_seeds.append(ip_bx)
            else:
                row[f"arm2_bare_ipTM_{s_tag}"] = ""

        if a3_seeds:
            a3_mean = float(np.mean(a3_seeds))
            a3_std = float(np.std(a3_seeds))
            row["arm2_a3g3f_ipTM_mean"] = f"{a3_mean:.4f}"
            row["arm2_a3g3f_ipTM_std"] = f"{a3_std:.4f}"
        else:
            a3_mean = None
            row["arm2_a3g3f_ipTM_mean"] = ""
            row["arm2_a3g3f_ipTM_std"] = ""

        if bare_seeds:
            b_mean = float(np.mean(bare_seeds))
            row["arm2_bare_ipTM_mean"] = f"{b_mean:.4f}"
        else:
            b_mean = None
            row["arm2_bare_ipTM_mean"] = ""

        if a3_mean is not None and b_mean is not None:
            row["delta_vs_bare_3seed_mean"] = f"{(a3_mean - b_mean):.4f}"
        else:
            row["delta_vs_bare_3seed_mean"] = ""

        row["glyco_ipSAE_total_3seed_mean"] = f"{float(np.mean(ips_seeds)):.4f}" if ips_seeds else ""
        if ctld_seeds:
            row["arm2_ctld_3seed_max"] = int(max(ctld_seeds))
            row["all_3seeds_ctld_zero"] = int(len(ctld_seeds) == 3 and max(ctld_seeds) == 0)
        else:
            row["arm2_ctld_3seed_max"] = ""
            row["all_3seeds_ctld_zero"] = 0

        a3_ip = w4._as_float_opt(row.get("arm2_a3g3f_ipTM"))

        # 2) Decoys N523 & N767 (+A3G3F)
        for dtag, ddir in (("n523", n523_dir), ("n767", n767_dir)):
            if row.get(f"decoy_{dtag}_iptm") not in ("", None):
                continue
            d_res = gb.resolve_af3_run_files(ddir, f"{did_lo}_decoy_{dtag}", bare=False) if ddir.exists() else None
            if d_res is not None:
                ds = json.loads(d_res[0].read_text(encoding="utf-8"))
                dv = float(gb.extract_af3_chain_iptms(ds, bare=False)["glyco_ipTM"])
                row[f"decoy_{dtag}_iptm"] = f"{dv:.4f}"
            else:
                row[f"decoy_{dtag}_iptm"] = ""

        # 3) arm2+A1G0F and arm2+A3G0F specificity contrasts
        for gf, gf_dir, ip_col, d_col in (
            ("A1G0F", a1g0f_dir, "arm2_a1g0f_ipTM", "delta_vs_a1g0f"),
            ("A3G0F", a3g0f_dir, "arm2_a3g0f_ipTM", "delta_vs_a3g0f"),
        ):
            res_gf = gb.resolve_af3_run_files(gf_dir, f"{did_lo}_{gf.lower()}", bare=False) if gf_dir.exists() else None
            if res_gf is not None:
                sc_gf = w5.score_arm2_a3g3f_complex(res_gf[0], res_gf[1], res_gf[2], bare=False, glycoform=gf)
                ip_gf = float(sc_gf.get(ip_col, sc_gf.get("arm2_glyco_ipTM", 0.0)))
                row[ip_col] = f"{ip_gf:.4f}"
                row[d_col] = f"{(a3_ip - ip_gf):.4f}" if a3_ip is not None else ""
            else:
                row[ip_col] = ""
                row[d_col] = ""

        # 4) Monomer AF3
        row["mono_plddt"] = ""
        row["mono_rmsd"] = ""
        m_res = gb.resolve_af3_run_files(mono_dir, f"{did_lo}_mono", bare=False) if mono_dir.exists() else None
        if m_res is not None:
            mc = json.loads(m_res[1].read_text(encoding="utf-8"))
            pl = [float(x) for x in (mc.get("atom_plddts") or [])]
            if pl:
                mean_pl = sum(pl) / len(pl)
                row["mono_plddt"] = f"{(mean_pl * 100.0 if mean_pl <= 1.0 else mean_pl):.2f}"
            h_res = gb.resolve_af3_run_files(a3_s1_dir, did, bare=False) if a3_s1_dir.exists() else None
            if h_res is not None:
                m_atoms = w3.parse_mmcif_heavy_atoms(m_res[2])
                h_atoms = w3.parse_mmcif_heavy_atoms(h_res[2])
                m_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in m_atoms if x["chain"] == "A" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                h_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in h_atoms if x["chain"] == "B" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                if len(m_ca) >= 3 and len(m_ca) == len(h_ca):
                    _, _, m_rmsd = w3.kabsch_align(m_ca, h_ca)
                    row["mono_rmsd"] = f"{m_rmsd:.3f}"

        # 5) His6 (N_his, C_his on arm2 + A3G3F)
        row["histag_n_iptm"] = ""
        row["histag_c_iptm"] = ""
        ht_vars = mc2.build_histag_variants(seq)
        ht_seq_ok = int(any(v["seq_ok"] for v in ht_vars.values()))
        row["histag_seq_ok"] = ht_seq_ok
        row["histag_pass"] = ""
        if ht_dir.exists():
            ht_vals: list[float] = []
            for ttag, col_k in (("n_his", "histag_n_iptm"), ("c_his", "histag_c_iptm")):
                h_res = gb.resolve_af3_run_files(ht_dir, f"{did_lo}_{ttag}", bare=False)
                if h_res is not None:
                    hv = float(gb.extract_af3_chain_iptms(json.loads(h_res[0].read_text(encoding="utf-8")), bare=False)["glyco_ipTM"])
                    row[col_k] = f"{hv:.4f}"
                    ht_vals.append(hv)
            if ht_vals:
                row["histag_pass"] = int(max(ht_vals) >= 0.45 and bool(ht_seq_ok))

        # 6) GPU tmol + Python SC with unrelaxed AF3 fallback + post-relax stereo/pucker
        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        row["sc_source"] = ""
        row["post_relax_ring_pucker_ok"] = ""
        row["post_relax_stereo_reasons"] = ""

        rel_cif = rel_dir / f"{did}_glyco_relaxed.cif"
        holo_cif_p = Path(str(row["holo_struct"])) if row.get("holo_struct") else None
        if rel_cif.exists():
            if w4._as_float_opt(row.get("sc_python")) is not None:
                row["sc_source"] = "tmol_relaxed"
            else:
                sc_rel = compute_structure_sc_python(rel_cif)
                if sc_rel is not None:
                    row["sc_python"] = f"{sc_rel:.4f}"
                    row["sc_source"] = "tmol_relaxed"
            try:
                rel_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(rel_cif))
                st_rel = gb.check_glycan_stereochemistry(
                    rel_atoms, asn_res_id=ARM2_N624_POS, expected_n_sugars=A3G3F_N_SUGARS
                )
                row["post_relax_ring_pucker_ok"] = w4.compute_glyco_ring_pucker_ok(st_rel)
                row["post_relax_stereo_ok"] = int(st_rel["glyco_stereo_ok"])
                row["post_relax_stereo_reasons"] = _stereo_failure_reasons(st_rel)
                row["glyco_ring_pucker_ok"] = row["post_relax_ring_pucker_ok"]
                row["glyco_stereo_ok"] = row["post_relax_stereo_ok"]
            except Exception as exc:
                LOG.warning("stage2_report post-relax stereo audit failed for %s: %s", did, exc)
                row["post_relax_stereo_reasons"] = f"audit_error:{exc}"
        elif holo_cif_p is not None and holo_cif_p.exists():
            if row["is_finalist"] == 1 or w4._as_float_opt(row.get("sc_python")) is None:
                sc_unrel = compute_structure_sc_python(holo_cif_p)
                if sc_unrel is not None:
                    row["sc_python"] = f"{sc_unrel:.4f}"
                    row["sc_source"] = "af3_unrelaxed"
                else:
                    row["sc_python"] = ""
            try:
                h_atoms = w4._to_gb_atoms(w3.parse_mmcif_heavy_atoms(holo_cif_p))
                st_unrel = gb.check_glycan_stereochemistry(
                    h_atoms, asn_res_id=ARM2_N624_POS, expected_n_sugars=A3G3F_N_SUGARS
                )
                row["post_relax_stereo_reasons"] = _stereo_failure_reasons(st_unrel)
            except Exception:
                pass

        # 7) Full-enzyme steric clash check (Sushi4 Kabsch alignment onto full_bare_model.cif)
        row["full_enzyme_hv25"] = ""
        row["full_enzyme_ca38"] = ""
        row["full_enzyme_clash_ok"] = ""
        row["full_enzyme_s4_start_res"] = ""
        if fb_atoms is not None and fb_cif_p is not None and holo_cif_p is not None and holo_cif_p.exists():
            try:
                fe = compute_full_enzyme_clash(
                    holo_cif_p,
                    fb_cif_p,
                    arm2_seq=arm2_seq,
                    full_bare_atoms=fb_atoms,
                )
                row["full_enzyme_hv25"] = fe["full_enzyme_hv25"]
                row["full_enzyme_ca38"] = fe["full_enzyme_ca38"]
                row["full_enzyme_clash_ok"] = fe["full_enzyme_clash_ok"]
                row["full_enzyme_s4_start_res"] = fe["full_enzyme_s4_start_res"]
            except Exception as exc:
                LOG.warning("full_enzyme_clash failed for %s: %s", did, exc)

        # 8) Orthogonal Chai-1 cross-check
        c1 = chai_map.get(did, {})
        row["chai1_glyco_ipTM"] = c1.get("chai1_glyco_ipTM", "")
        row["chai1_bare_ipTM"] = c1.get("chai1_bare_ipTM", "")
        row["chai1_delta_ipTM"] = c1.get("chai1_delta_ipTM", "")

        # 9) Strict Wave 8 GO/NO-GO & Tier-2 evaluation
        ev = evaluate_wave8_go_nogo(row)
        row["go_nogo_pass"] = ev["go_nogo_pass"]
        row["go_nogo_reasons"] = ";".join(ev["go_nogo_reasons"]) if ev["go_nogo_reasons"] else "PASS"
        row["wave8_tier2_pass"] = ev["wave8_tier2_pass"]
        row["wave8_tier2_reasons"] = ";".join(ev["wave8_tier2_reasons"]) if ev["wave8_tier2_reasons"] else "PASS"
        master.append(row)

    master.sort(
        key=lambda x: (
            int(x.get("go_nogo_pass") or 0),
            int(x.get("wave8_tier2_pass") or 0),
            int(x.get("is_finalist") or 0),
            w4._as_float_opt(x.get("delta_vs_bare_3seed_mean"))
            if w4._as_float_opt(x.get("delta_vs_bare_3seed_mean")) is not None
            else -9.0,
            w4._as_float_opt(x.get("arm2_a3g3f_ipTM_mean")) or 0.0,
        ),
        reverse=True,
    )

    preferred_cols = [
        "campaign_id", "cycle", "arm", "seed_id", "checkpoint_id", "variant_type", "is_finalist",
        "selection_tier", "stage2b_rank_score", "target_glycoform", "source_backbone", "sequence_track", "design_id",
        "binder_len", "iptm", "ipsae", "plddt",
        "arm2_a3g3f_ipTM", "arm2_a3g3f_ipTM_s1", "arm2_a3g3f_ipTM_s2", "arm2_a3g3f_ipTM_s3",
        "arm2_a3g3f_ipTM_mean", "arm2_a3g3f_ipTM_std",
        "arm2_bare_ipTM", "arm2_bare_ipTM_s1", "arm2_bare_ipTM_s2", "arm2_bare_ipTM_s3",
        "arm2_bare_ipTM_mean", "delta_vs_bare", "delta_vs_bare_3seed_mean",
        "glyco_ipSAE_total", "glyco_ipSAE_total_s1", "glyco_ipSAE_total_s2", "glyco_ipSAE_total_s3",
        "glyco_ipSAE_total_3seed_mean",
        "arm2_ctld_contacts", "arm2_ctld_contacts_s1", "arm2_ctld_contacts_s2", "arm2_ctld_contacts_s3",
        "arm2_ctld_3seed_max", "all_3seeds_ctld_zero",
        "arm2_a1g0f_ipTM", "delta_vs_a1g0f", "arm2_a3g0f_ipTM", "delta_vs_a3g0f",
        "decoy_n523_iptm", "decoy_n767_iptm",
        "chai1_glyco_ipTM", "chai1_bare_ipTM", "chai1_delta_ipTM",
        "glyco_ipSAE_glycan", "arm2_bare_ipSAE", "delta_ipSAE_vs_bare",
        "sushi4_aligned_core_rmsd",
        "glycan_contacts_45", "n_sugars_contacted", "nonstem_sugars_hit", "nonstem_man_gal_fuc_hit",
        "glycan_hbonds_35", "ch_pi_contacts",
        "gal_contacts_45", "n_gal_contacted", "gal_hbonds_35",
        "outer_branch_contacts_45", "stem_contacts_45", "branch_to_stem_ratio",
        "glycan_delta_rasa", "sushi4_rim_residues", "arm2_neck_contacts",
        "full_enzyme_hv25", "full_enzyme_ca38", "full_enzyme_clash_ok", "full_enzyme_s4_start_res",
        "mono_plddt", "mono_rmsd", "histag_n_iptm", "histag_c_iptm", "histag_seq_ok", "histag_pass",
        "reglyco_n_glycans", "reglyco_max_block", "reglyco_min_block",
        "reglyco_max_frac17", "reglyco_median_mind", "reglyco_pass", "reglyco_profile",
        "sc_python", "sc_source", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
        "biotite_dSASA", "tmol_E_per_dSASA_x100",
        "glyco_stereo_ok", "glyco_ring_pucker_ok",
        "post_relax_stereo_ok", "post_relax_ring_pucker_ok", "post_relax_stereo_reasons",
        "stage1_J", "stage1_ipsae_min_glyco", "stage1_iptm_glyco", "stage1_delta_iptm",
        "stage1_iptm_decoy_n523", "stage1_nonstem_sugars_hit", "stage1_ch_pi_contacts",
        "stage1_glycan_contacts_45", "stage1_arm2_ctld_contacts",
        "cys_cnt", "pro_cnt", "sequon_cnt", "max_hydropatch", "mpnn_mode",
        "go_nogo_pass", "go_nogo_reasons", "wave8_tier2_pass", "wave8_tier2_reasons", "sequence",
    ]
    extra = [k for r in master for k in r if k not in preferred_cols]
    all_cols = list(dict.fromkeys(preferred_cols + extra))
    master_tsv = out_dir / "wave8_master.tsv"
    gb.write_tsv(master_tsv, master, all_cols)

    grp_rows: list[dict[str, Any]] = []
    for arm in WAVE8_ARMS:
        sub = [r for r in master if r.get("arm") == arm]
        if not sub:
            continue
        a3_vals = [v for v in (w4._as_float_opt(r.get("arm2_a3g3f_ipTM_mean")) for r in sub) if v is not None]
        db_vals = [v for v in (w4._as_float_opt(r.get("delta_vs_bare_3seed_mean")) for r in sub) if v is not None]
        n523_vals = [v for v in (w4._as_float_opt(r.get("decoy_n523_iptm")) for r in sub) if v is not None]
        grp_rows.append(
            {
                "arm": arm,
                "variant_type": "direct",
                "n_designs": len(sub),
                "n_finalists": sum(int(r.get("is_finalist") or 0) for r in sub),
                "n_go_nogo_pass": sum(int(r.get("go_nogo_pass") or 0) for r in sub),
                "n_tier2_pass": sum(int(r.get("wave8_tier2_pass") or 0) for r in sub),
                "mean_arm2_a3g3f_ipTM_mean": round(sum(a3_vals) / len(a3_vals), 4) if a3_vals else "",
                "mean_delta_vs_bare_3seed_mean": round(sum(db_vals) / len(db_vals), 4) if db_vals else "",
                "mean_decoy_n523_iptm": round(sum(n523_vals) / len(n523_vals), 4) if n523_vals else "",
            }
        )
    gb.write_tsv(
        out_dir / "stage_summary.tsv",
        grp_rows,
        [
            "arm", "variant_type", "n_designs", "n_finalists", "n_go_nogo_pass",
            "n_tier2_pass", "mean_arm2_a3g3f_ipTM_mean", "mean_delta_vs_bare_3seed_mean", "mean_decoy_n523_iptm",
        ]
        if not grp_rows
        else None,
    )

    s1_arm_rows = (
        gb.read_tsv(out_dir / "stage1" / "stage1_arm_summary.tsv")
        if (out_dir / "stage1" / "stage1_arm_summary.tsv").exists()
        else []
    )
    n_pass = sum(int(r.get("go_nogo_pass") or 0) for r in master)
    n_t2 = sum(int(r.get("wave8_tier2_pass") or 0) for r in master)
    summary_payload = {
        "status": "COMPLETE",
        "go_nogo_decision": "GO" if n_pass >= 1 else "NO-GO",
        "tier2_decision": "TIER2_PASS" if n_t2 >= 1 else "NO-GO",
        "n_master_designs": len(master),
        "n_finalists": len(fin_ids),
        "n_go_nogo_pass": n_pass,
        "n_tier2_pass": n_t2,
        "stage1_arms": s1_arm_rows,
        "stage2_groups": grp_rows,
        "master_tsv": str(master_tsv),
    }
    _write_json(out_dir / "wave8_summary.json", summary_payload)
    LOG.info(
        "stage2_report wrote %d rows to %s (finalists=%d, go_nogo_pass=%d, tier2_pass=%d, decision=%s)",
        len(master), master_tsv, len(fin_ids), n_pass, n_t2, summary_payload["go_nogo_decision"],
    )
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_s1 = sub.add_parser("stage1_3state_af3hall")
    p_s1.add_argument("--run", required=True)
    p_s1.add_argument("--out-dir", required=True)
    p_s1.add_argument("--wave7-master", default=DEFAULT_WAVE7_MASTER)
    p_s1.add_argument("--arm2-fasta", default="")
    p_s1.add_argument("--n523-fasta", default="")
    p_s1.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s1.add_argument("--steps", type=int, default=90)
    p_s1.add_argument("--max-per-traj", type=int, default=3)
    p_s1.add_argument("--min-hamming", type=int, default=4)
    p_s1.add_argument("--tmp-root", default=DEFAULT_TMP_ROOT)
    p_s1.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s1.set_defaults(func=cmd_stage1_3state_af3hall)

    p_s2ap = sub.add_parser("stage2a_prep")
    p_s2ap.add_argument("--run", required=True)
    p_s2ap.add_argument("--out-dir", required=True)
    p_s2ap.add_argument("--arm2-fasta", default="")
    p_s2ap.add_argument("--n523-fasta", default="")
    p_s2ap.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s2ap.set_defaults(func=cmd_stage2a_prep)

    p_s2aa = sub.add_parser("stage2a_af3")
    p_s2aa.add_argument("--out-dir", required=True)
    p_s2aa.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s2aa.set_defaults(func=cmd_stage2a_af3)

    p_s2rg = sub.add_parser("stage2a_prep_reglyco")
    p_s2rg.add_argument("--out-dir", required=True)
    p_s2rg.set_defaults(func=cmd_stage2a_prep_reglyco)

    p_s2sel = sub.add_parser("stage2a_select_and_prep_2b")
    p_s2sel.add_argument("--run", required=True)
    p_s2sel.add_argument("--out-dir", required=True)
    p_s2sel.add_argument("--arm2-fasta", default="")
    p_s2sel.add_argument("--n767-fasta", default="")
    p_s2sel.add_argument("--msa-json", default=DEFAULT_MSA_JSON)
    p_s2sel.add_argument("--max-finalists", type=int, default=6)
    p_s2sel.set_defaults(func=cmd_stage2a_select_and_prep_2b)

    p_s2ba = sub.add_parser("stage2b_af3")
    p_s2ba.add_argument("--out-dir", required=True)
    p_s2ba.add_argument("--jax-cache-dir", default=DEFAULT_JAX_CACHE)
    p_s2ba.set_defaults(func=cmd_stage2b_af3)

    p_s2c1 = sub.add_parser("stage2b_chai1")
    p_s2c1.add_argument("--run", required=True)
    p_s2c1.add_argument("--out-dir", required=True)
    p_s2c1.add_argument("--arm2-fasta", default="")
    p_s2c1.add_argument("--max-chai1", type=int, default=4)
    p_s2c1.set_defaults(func=cmd_stage2b_chai1)

    p_s2r = sub.add_parser("stage2_report")
    p_s2r.add_argument("--out-dir", required=True)
    p_s2r.add_argument("--run", default="")
    p_s2r.add_argument("--arm2-fasta", default="")
    p_s2r.add_argument("--full-bare-cif", default=DEFAULT_FULL_BARE_CIF)
    p_s2r.set_defaults(func=cmd_stage2_report)

    for sp in (p_s1, p_s2ap, p_s2aa, p_s2rg, p_s2sel, p_s2ba, p_s2c1, p_s2r):
        sp.add_argument("--seed", type=int, default=argparse.SUPPRESS)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(name)s] %(message)s",
    )
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
