#!/usr/bin/env python3
"""Parallel Google Colab Phase 3 Runner for Wave 11 Constrained AF3H (4 Seeded Leads + 2 Blank Controls).

Key safety & operational features:
  - Resolves `colab` binary dynamically via `shutil.which("colab") or Path.home() / ".local/bin/colab"`
    (no hardcoded macOS paths).
  - Packages a self-contained trajectory bundle (`af3_hall/`, `full_bare_model.cif`,
    `sushi4_549_632_mature.fasta`, pre-cropped 770-row unpaired `sushi4_549_632_unpaired_msa.json`
    with `pairedMsa=""` and `templates=[]`, `colab_af3_hall_worker.py`, and per-trajectory config).
  - HARD SECURITY RULE: NEVER bundles or copies private `af3.bin` weights from `work`. Mounts
    Google Drive (`colab drivemount -s <sess> /content/drive`) and resolves `--drive-af3-path`
    inside the Colab VM, failing loudly & stopping the VM cleanly if missing.
  - Pro+ concurrency (`--max-concurrent`, default 3), GPU priority (`A100,L4,H100`), isolated
    per-session `--config`, `COLAB_CLI_ASSIGN_RETRIES=1`, `8s` launch stagger, `412 TooManyAssignments`
    backoff retry, `STOP_SWARM` sentinel, incremental step monitoring + blank-control early-kill at
    step >= 80 if `min_2seed < 0.25`, mandatory `stop -s <sess>` in `try/finally`, and post-run
    `colab --auth=oauth2 sessions` leak check.

Usage:
  # CPU-only dry-check (ZERO Colab VMs provisioned):
  python3 glyco_binders/scripts/run_wave11_phase3_colab.py --dry-check

  # Launch Phase 3 swarm (ONLY after Phase 2 GO Gate + Argon Gate B ACCEPTED):
  python3 glyco_binders/scripts/run_wave11_phase3_colab.py --run --max-concurrent 3
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
COLAB_SCRIPTS = REPO_ROOT / "scripts" / "colab"
for _p in (str(HALL_ROOT), str(COLAB_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import predictor, proposals, structure  # noqa: E402
from af3_hall.config import AA3_TO_1, build_states_from_config, load_config  # noqa: E402

DEFAULT_MANIFEST = REPO_ROOT / "glyco_binders/results/wave11_phase2_seeds/selected_top4_and_controls.tsv"
DEFAULT_SUSHI4_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
DEFAULT_SUSHI4_MSA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_unpaired_msa.json"
DEFAULT_FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/results/wave11_phase3_colab"
DEFAULT_WORKER_SCRIPT = REPO_ROOT / "glyco_binders/scripts/colab_af3_hall_worker.py"
DEFAULT_PILOT_CONFIG = REPO_ROOT / "glyco_binders/configs/wave11_phase2_pilot.yaml"
STOP_SWARM_FILENAME = "STOP_SWARM"

# Optional decoy_n523 Sushi3 (N523 = mature 498, resi 448..548, 101 aa) loaded only when --enable-decoy-n523
DEFAULT_DECOY_N523_RANGE = (448, 548)
DEFAULT_DECOY_N523_N_POS = 51  # 448 + 51 - 1 = 498 mature = P28175 N523

FORBIDDEN_BUNDLE_PATTERNS: tuple[str, ...] = ("af3.bin", "af3_model", ".bin.zst")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [phase3-colab] {msg}", flush=True)


def resolve_colab_bin(explicit: str | Path | None = None) -> Path:
    """Resolve `colab` CLI binary cleanly on Linux/macOS without hardcoded user paths."""
    if explicit:
        return Path(explicit)
    found = shutil.which("colab")
    if found:
        return Path(found)
    return Path.home() / ".local" / "bin" / "colab"


def has_stop_swarm_sentinel(out_dir: Path) -> bool:
    return (Path(out_dir) / STOP_SWARM_FILENAME).exists()


def parse_usage_cu(output: str) -> dict[str, Any]:
    bal = rate = active = None
    m_bal = re.search(r"Current balance:\s*([-+]?\d*\.?\d+)", output)
    if m_bal:
        bal = float(m_bal.group(1))
    m_rate = re.search(r"Usage rate:\s*([-+]?\d*\.?\d+)", output)
    if m_rate:
        rate = float(m_rate.group(1))
    m_act = re.search(r"Active assignments:\s*(\d+)", output)
    if m_act:
        active = int(m_act.group(1))
    return {"balance_cu": bal, "usage_rate_hr": rate, "active_assignments": active, "raw": output.strip()}


def query_usage(colab_bin: Path) -> dict[str, Any]:
    proc = subprocess.run([str(colab_bin), "--auth=oauth2", "usage"], text=True, capture_output=True, check=True)
    return parse_usage_cu((proc.stdout or "") + "\n" + (proc.stderr or ""))


def query_sessions(colab_bin: Path) -> list[str]:
    proc = subprocess.run([str(colab_bin), "--auth=oauth2", "sessions"], text=True, capture_output=True, check=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "No active sessions found" in out:
        return []
    return [ln.strip() for ln in out.splitlines() if ln.strip() and not ln.startswith("[colab]")]


def _find_ssh_pubkey() -> Path | None:
    ssh_dir = Path.home() / ".ssh"
    if not ssh_dir.exists():
        return None
    for name in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"):
        p = ssh_dir / name
        if p.exists():
            return p
    pubs = sorted(ssh_dir.glob("*.pub"))
    return pubs[0] if pubs else None


def _colab_cmd(
    colab_bin: Path,
    cfg_path: Path,
    subargs: Sequence[str],
    *,
    log_fh: Any | None = None,
    check: bool = True,
    env_override: dict[str, str] | None = None,
    cmd_timeout: float | None = 300.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(colab_bin), "--auth=oauth2", "--config", str(cfg_path), *subargs]
    run_env = os.environ.copy()
    if env_override:
        run_env.update(env_override)
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, env=run_env, timeout=cmd_timeout)
    except subprocess.TimeoutExpired as exc:
        if log_fh is not None:
            log_fh.write(f"$ {' '.join(cmd)}\n[TIMEOUT after {cmd_timeout}s]\n")
            log_fh.flush()
        if check:
            raise RuntimeError(f"Colab command timed out after {cmd_timeout}s: {' '.join(cmd)}") from exc
        return subprocess.CompletedProcess(cmd, 124, exc.stdout or "", exc.stderr or "timeout")
    if log_fh is not None:
        log_fh.write(f"$ {' '.join(cmd)}\n")
        if proc.stdout:
            log_fh.write(proc.stdout + "\n")
        if proc.stderr:
            log_fh.write("[STDERR]\n" + proc.stderr + "\n")
        log_fh.flush()
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Colab command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"{proc.stderr[-1500:]}\n{proc.stdout[-1500:]}"
        )
    return proc


def build_phase3_trajectories(
    manifest_tsv: Path = DEFAULT_MANIFEST,
    *,
    base_config_path: Path = DEFAULT_PILOT_CONFIG,
    steps: int = 120,
    base_seed: int = 20261129,
    enable_decoy_n523: bool = False,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    blank_early_kill_step: int = 80,
    blank_early_kill_min2_iptm: float = 0.25,
    drive_af3_path: str | None = None,
    drive_jax_cache: str = "/content/drive/MyDrive/af3_jax_cache",
    drive_af3_cache: str = "/content/drive/MyDrive/af3_cache",
    drive_mpnn_dir: str | None = None,
    allow_no_mpnn: bool = False,
) -> list[dict[str, Any]]:
    """Build all 6 hardened Phase 3 trajectory specifications (4 seeded leads + 2 blank controls)."""
    base_cfg = load_config(base_config_path)
    decoy_seq: str | None = None
    if enable_decoy_n523:
        fb_cx = structure.load_structure(full_bare_cif, target_chain="A", binder_chain="A")
        fb_seq = "".join(AA3_TO_1[r] for r in fb_cx.target.resnames)
        lo, hi = DEFAULT_DECOY_N523_RANGE
        decoy_seq = fb_seq[lo - 1 : hi]

    with manifest_tsv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 6:
        raise ValueError(f"Expected 6 rows (4 seeds + 2 blank controls) in {manifest_tsv}, got {len(rows)}")

    trajs: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        did = str(row["design_id"]).strip()
        role = str(row["selection_role"]).strip()
        is_blank = ("BLANK" in role.upper()) or (str(row.get("fold_id") or "") == "blank_control")
        seq = str(row["sequence"]).strip().upper()
        proposals.validate_binder_seq(seq, f"phase3 {did}", exclude_aa="CP", forbid_sequon=True)
        if not (110 <= len(seq) <= 140):
            raise ValueError(f"{did} length {len(seq)} outside 110..140 aa")

        sub_chains = [x.strip() for x in str(row.get("sub_epitope_chains") or "H,K,N").split(",") if x.strip()]
        traj_id = f"p3_{idx:02d}_{'blank' if is_blank else 'seed'}_{did}"
        # Keep Colab session name concise & alphanumeric-dash safe
        sess_slug = re.sub(r"[^a-zA-Z0-9_-]+", "", f"w11p3_{idx:02d}_{'ctl' if is_blank else 's'}")[:28]

        cfg = dict(base_cfg)
        cfg.update(
            {
                "name": traj_id,
                "job": traj_id,
                "source_backbone": did,
                "out_dir": f"/content/work_af3h/run_{traj_id}",
                "out_root": "/content/work_af3h",
                "log_dir": f"/content/work_af3h/run_{traj_id}",
                "tmp_root": "/content/work_af3h/tmp",
                "jax_cache_dir": "/content/jax_cache_af3",
                "af3_dir": "/content/alphafold3",
                "db_dir": "/content/af3_cache",
                "relax_python": "python3",
                "target_fasta": "/content/work_af3h/inputs/sushi4_549_632_mature.fasta",
                "target_msa_json": "/content/work_af3h/inputs/sushi4_549_632_unpaired_msa.json",
                "full_bare_steric_cif": "/content/work_af3h/inputs/full_bare_model.cif",
                "model_dir": "/content/work_af3h/af3_models",
                "mpnn_dir": "/content/LigandMPNN",
                "mpnn_python": "python3",
                "mpnn_checkpoint": "/content/LigandMPNN/model_params/ligandmpnn_v_32_010_25.pt",
                "soluble_mpnn_checkpoint": "/content/LigandMPNN/model_params/solublempnn_v_48_020.pt",
                "binder_seq": seq,
                "binder_length": len(seq),
                "steps": int(steps),
                "seed": int(base_seed + idx * 1000),
                "glycan_sub_epitope_chains": sub_chains,
                "mask_mode": "all" if is_blank else "interface",
                "decoy_n523_seq": decoy_seq if enable_decoy_n523 else None,
                "decoy_n523_n_pos": DEFAULT_DECOY_N523_N_POS,
                "w_decoy_n523": 2.0 if enable_decoy_n523 else 0.0,
                # Phase 2.1 calibrated two-tier clash + bounded full_bare barrier + scoped anomer defaults
                "glyco_clash_cutoff": float(base_cfg.get("glyco_clash_cutoff", 2.20)),
                "glyco_severe_clash_cutoff": float(base_cfg.get("glyco_severe_clash_cutoff", 1.85)),
                "glyco_min_clash_hard_cutoff": float(base_cfg.get("glyco_min_clash_hard_cutoff", 1.50)),
                "glyco_hard_clash_185_min_count": int(base_cfg.get("glyco_hard_clash_185_min_count", 2)),
                "glyco_hard_clash_220_min_count": int(base_cfg.get("glyco_hard_clash_220_min_count", 6)),
                "w_sugar_clash": float(0.40 if base_cfg.get("w_sugar_clash") is None else base_cfg["w_sugar_clash"]),
                "glyco_contact_anomer_cutoff": float(base_cfg.get("glyco_contact_anomer_cutoff", 4.5)),
                "w_full_bare_clash": float(base_cfg.get("w_full_bare_clash", 0.0)),
                "w_full_bare_clash_trigger": float(base_cfg.get("w_full_bare_clash_trigger", 0.40)),
                "w_full_bare_clash_cap": float(base_cfg.get("w_full_bare_clash_cap", 1.60)),
                "full_bare_clash_scale": float(base_cfg.get("full_bare_clash_scale", 80.0)),
                # Phase 3 Platinum 5-point calibration fixes
                "d0_glycan": 4.0,
                "w5_rmsd_core": 0.0,
                "mpnn_project_interval": 0,
                "mpnn_max_mutations": 4,
                "mpnn_surface_min_rasa": 0.35,
                "mpnn_distal_cutoff": 8.0,
                "burial_mode": "top2_nonroot",
                "f_bur_gly_target": 0.55,
                "w_ch_pi": 0.25,
                "ch_pi_cap": 3,
                "wf_cap_frac": 0.12,
                # Phase 3 v2 calibrated annealing temperature (exp 0.25 -> 0.05, half_life=35)
                "T_init": 0.25,
                "T_final": 0.05,
                "temp_schedule": "exp",
                "half_life": 35.0,
                "margin": 0.0,
            }
        )
        meta = {
            "traj_index": idx,
            "traj_id": traj_id,
            "session_name": sess_slug,
            "design_id": did,
            "selection_role": role,
            "is_blank_control": is_blank,
            "fold_id": str(row.get("fold_id") or ""),
            "binder_len": len(seq),
            "sub_epitope_chains": sub_chains,
            "early_kill_step": int(blank_early_kill_step) if is_blank else 0,
            "early_kill_min2_iptm": float(blank_early_kill_min2_iptm) if is_blank else 0.0,
            "drive_af3_path": drive_af3_path,
            "drive_jax_cache": drive_jax_cache,
            "drive_af3_cache": drive_af3_cache,
            "drive_mpnn_dir": drive_mpnn_dir,
            "allow_no_mpnn": bool(allow_no_mpnn),
        }
        trajs.append({"meta": meta, "config": cfg})
    return trajs


def build_phase3_bundle(
    traj: dict[str, Any],
    stage_dir: Path,
    *,
    af3_hall_dir: Path = HALL_ROOT / "af3_hall",
    worker_script: Path = DEFAULT_WORKER_SCRIPT,
    sushi4_fasta: Path = DEFAULT_SUSHI4_FASTA,
    sushi4_msa_json: Path = DEFAULT_SUSHI4_MSA,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    soluble_mpnn_weights: Path | None = None,
) -> Path:
    """Create a self-contained trajectory tarball for Colab upload (NEVER includes af3.bin!)."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta = traj["meta"]
    cfg = traj["config"]
    traj_id = str(meta["traj_id"])
    tar_path = stage_dir / f"{traj_id}_bundle.tar.gz"

    cfg_tmp = stage_dir / f"{traj_id}_config.json"
    meta_tmp = stage_dir / f"{traj_id}_meta.json"
    cfg_tmp.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(worker_script, arcname="colab_af3_hall_worker.py")
        tf.add(cfg_tmp, arcname="config.json")
        tf.add(meta_tmp, arcname="traj_meta.json")
        tf.add(sushi4_fasta, arcname="inputs/sushi4_549_632_mature.fasta")
        tf.add(sushi4_msa_json, arcname="inputs/sushi4_549_632_unpaired_msa.json")
        tf.add(full_bare_cif, arcname="inputs/full_bare_model.cif")
        for p in sorted(af3_hall_dir.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            rel = p.relative_to(af3_hall_dir)
            tf.add(p, arcname=f"af3_hall/{rel}")
        if soluble_mpnn_weights is not None and soluble_mpnn_weights.is_file():
            tf.add(soluble_mpnn_weights, arcname=f"mpnn/{soluble_mpnn_weights.name}")

    # Security verification: NEVER bundle private AF3 weights
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
        for nm in names:
            low = nm.lower()
            if any(pat in low for pat in FORBIDDEN_BUNDLE_PATTERNS):
                tar_path.unlink(missing_ok=True)
                raise SecurityError(f"Forbidden private weight pattern detected in bundle: {nm}")
    return tar_path


class SecurityError(RuntimeError):
    """Raised if private AF3 weights would ever be packaged into a Colab upload bundle."""


def check_blank_early_kill(
    steps_jsonl_text: str,
    *,
    is_blank_control: bool,
    kill_step: int = 80,
    min2_iptm_thresh: float = 0.25,
) -> tuple[bool, str]:
    """Check whether a blank negative control should early-stop at `step >= kill_step` if `best_min2 < thresh`."""
    if not is_blank_control or kill_step <= 0:
        return False, ""
    max_step = -1
    best_min2 = 0.0
    for ln in steps_jsonl_text.splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            continue
        st = int(row.get("step", -1))
        if st > max_step:
            max_step = st
        val = row.get("glycan_iptm_min2")
        if val is None:
            val = row.get("glycan_iptm", 0.0)
        best_min2 = max(best_min2, float(val or 0.0))
    if max_step >= int(kill_step) and best_min2 < float(min2_iptm_thresh):
        return True, (
            f"EARLY_KILL_BLANK_CTL: step={max_step}>={kill_step} with "
            f"best_glycan_iptm_min2={best_min2:.4f}<{min2_iptm_thresh:.2f}"
        )
    return False, ""


def run_dry_check(
    *,
    manifest_tsv: Path = DEFAULT_MANIFEST,
    base_config_path: Path = DEFAULT_PILOT_CONFIG,
    sushi4_fasta: Path = DEFAULT_SUSHI4_FASTA,
    sushi4_msa_json: Path = DEFAULT_SUSHI4_MSA,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    out_dir: Path = DEFAULT_OUT_DIR,
    steps: int = 120,
    enable_decoy_n523: bool = False,
    drive_af3_path: str | None = None,
) -> dict[str, Any]:
    """Zero-VM CPU verification of all 6 Phase 3 trajectory configs, MSA, alignment, and bundles."""
    # 1) Verify Sushi4 FASTA + pre-cropped unpaired MSA JSON + full_bare alignment
    s4_seq = "".join(
        ln.strip() for ln in sushi4_fasta.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")
    ).upper()
    if len(s4_seq) != 84 or s4_seq[50:53] != "NGT":
        raise ValueError(f"Invalid Sushi4 FASTA {sushi4_fasta}: len={len(s4_seq)}, pos51={s4_seq[50:53]!r}")

    msa_payload = json.loads(sushi4_msa_json.read_text(encoding="utf-8"))
    unp, par, tpl = predictor.extract_msa_fields(msa_payload, s4_seq)
    n_msa_rows = sum(1 for ln in unp.splitlines() if ln.startswith(">"))
    if n_msa_rows < 500 or par != "" or tpl != []:
        raise ValueError(f"Invalid pre-cropped MSA JSON: rows={n_msa_rows}, paired_len={len(par)}, tpl={len(tpl)}")

    smap = structure.load_full_bare_steric_map(
        full_bare_cif, s4_range=(549, 632), exclude_ranges=((549, 632), (630, 669))
    )
    rot, mc, tc = structure.kabsch_align(smap.s4_ca.copy(), smap.s4_ca)
    align_rmsd = float(np.sqrt(np.mean(np.sum(((smap.s4_ca - mc) @ rot + tc - smap.s4_ca) ** 2, axis=1))))
    if align_rmsd > 1e-6:
        raise ValueError(f"Sushi4 alignment RMSD {align_rmsd:.6f} > 1e-6")

    # 2) Build all 6 trajectory configs + tarballs in a staging dir and validate every AF3 JSON & bundle
    trajs = build_phase3_trajectories(
        manifest_tsv,
        base_config_path=base_config_path,
        steps=steps,
        enable_decoy_n523=enable_decoy_n523,
        full_bare_cif=full_bare_cif,
        drive_af3_path=drive_af3_path,
    )
    stage_dir = out_dir / "dry_check_stage"
    traj_summaries: list[dict[str, Any]] = []
    for t in trajs:
        meta = t["meta"]
        cfg = t["config"]
        # Validate config schema via load_config + local AF3 JSON generation
        cfg_local = dict(cfg)
        cfg_local["target_fasta"] = str(sushi4_fasta)
        cfg_local["target_msa_json"] = str(sushi4_msa_json)
        cfg_local["full_bare_steric_cif"] = str(full_bare_cif)
        states = build_states_from_config(cfg_local)
        msa_cache = {(str(sushi4_msa_json), s4_seq): (unp, "", [])}
        g_json = predictor.build_state_af3_json(
            meta["traj_id"], states[0], {"B": cfg["binder_seq"]}, msa_cache=msa_cache, seed=11
        )
        lig_map = {e["ligand"]["id"]: e["ligand"]["ccdCodes"][0] for e in g_json["sequences"] if "ligand" in e}
        assert len(lig_map) == 12
        assert {c: lig_map[c] for c in meta["sub_epitope_chains"]} == {"H": "MAN", "K": "NAG", "N": "GAL"}
        assert g_json["sequences"][0]["protein"]["pairedMsa"] == ""
        assert g_json["sequences"][0]["protein"]["templates"] == []
        glyco_tokens = len(s4_seq) + len(cfg["binder_seq"]) + 146
        assert glyco_tokens <= 384, f"Token overflow for {meta['traj_id']}: {glyco_tokens}"

        tar_p = build_phase3_bundle(
            t,
            stage_dir,
            sushi4_fasta=sushi4_fasta,
            sushi4_msa_json=sushi4_msa_json,
            full_bare_cif=full_bare_cif,
        )
        traj_summaries.append(
            {
                "traj_id": meta["traj_id"],
                "session_name": meta["session_name"],
                "selection_role": meta["selection_role"],
                "is_blank_control": meta["is_blank_control"],
                "binder_len": meta["binder_len"],
                "glyco_tokens": glyco_tokens,
                "seed": cfg["seed"],
                "sub_epitope_chains": meta["sub_epitope_chains"],
                "states": [s["name"] for s in states],
                "bundle_path": str(tar_p),
                "bundle_bytes": tar_p.stat().st_size,
            }
        )

    return {
        "status": "PHASE3_COLAB_DRY_CHECK_PASS",
        "colab_bin": str(resolve_colab_bin()),
        "n_trajectories": len(traj_summaries),
        "n_seeded": sum(1 for x in traj_summaries if not x["is_blank_control"]),
        "n_blank_controls": sum(1 for x in traj_summaries if x["is_blank_control"]),
        "sushi4_len": len(s4_seq),
        "sushi4_align_rmsd_A": round(align_rmsd, 6),
        "unpaired_msa_rows": n_msa_rows,
        "paired_msa_len": 0,
        "full_bare_domain_atoms": int(len(smap.domain_heavy_xyz)),
        "trajectories": traj_summaries,
    }


def run_trajectory_on_colab(
    traj: dict[str, Any],
    *,
    bundle_tar: Path,
    out_dir: Path,
    colab_bin: Path,
    gpu_preference: Sequence[str] = ("A100", "L4", "H100"),
    stagger_sec: float = 0.0,
    poll_interval_sec: float = 45.0,
    max_polls: int = 240,
) -> dict[str, Any]:
    """Provision 1 Colab VM, mount Drive, run detached AF3H trajectory, monitor steps, download results, ALWAYS stop VM."""
    meta = traj["meta"]
    traj_id = str(meta["traj_id"])
    session = str(meta["session_name"])
    is_blank = bool(meta["is_blank_control"])

    if has_stop_swarm_sentinel(out_dir):
        log(f"[{session}] STOP_SWARM sentinel detected; skipping {traj_id}.")
        return {"traj_id": traj_id, "session": session, "status": "STOPPED", "reason": "STOP_SWARM"}

    if stagger_sec > 0.0:
        time.sleep(float(stagger_sec))
        if has_stop_swarm_sentinel(out_dir):
            log(f"[{session}] STOP_SWARM sentinel detected after stagger; skipping {traj_id}.")
            return {"traj_id": traj_id, "session": session, "status": "STOPPED", "reason": "STOP_SWARM"}

    cfg_path = Path(tempfile.gettempdir()) / f"colab_cfg_{session}.json"
    if cfg_path.exists():
        cfg_path.unlink()

    traj_out = out_dir / traj_id
    traj_out.mkdir(parents=True, exist_ok=True)
    host_log = traj_out / f"{session}_host.log"
    t0 = time.time()
    chosen_gpu = ""
    remote_bundle = f"/content/{bundle_tar.name}"
    remote_out_tar = f"/content/{traj_id}_out.tar.gz"
    local_out_tar = traj_out / f"{traj_id}_out.tar.gz"
    early_kill_reason = ""

    with host_log.open("w", encoding="utf-8") as lf:
        try:
            # 1) Provision VM with GPU priority fallback + 412 TooManyAssignments / 503 retry
            fast_env = {"COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "2"}
            for wait_round in range(180):
                if has_stop_swarm_sentinel(out_dir):
                    return {"traj_id": traj_id, "session": session, "status": "STOPPED", "reason": "STOP_SWARM"}
                hit_limit = False
                for gpu in gpu_preference:
                    log(f"[{session}] Provisioning GPU={gpu} for {traj_id}...")
                    proc = _colab_cmd(
                        colab_bin, cfg_path, ["new", "-s", session, "--gpu", gpu],
                        log_fh=lf, check=False, env_override=fast_env,
                    )
                    if proc.returncode == 0:
                        chosen_gpu = gpu
                        log(f"[{session}] Provisioned {gpu} cleanly.")
                        break
                    err_txt = (proc.stderr or "") + "\n" + (proc.stdout or "")
                    if (
                        "toomanyassignmentserror" in err_txt.lower()
                        or "too many assignments" in err_txt.lower()
                        or "precondition failed" in err_txt.lower()
                        or "412" in err_txt
                    ):
                        hit_limit = True
                        log(f"[{session}] 412 TooManyAssignments; waiting 45s ({wait_round + 1}/180)...")
                        break
                    log(f"[{session}] GPU={gpu} unavailable; trying next...")
                if chosen_gpu:
                    break
                if wait_round >= 60 and not hit_limit:
                    break
                time.sleep(45.0 if hit_limit else 30.0)
            if not chosen_gpu:
                raise RuntimeError(f"[{session}] Failed to provision any GPU from {gpu_preference}")

            # 2) Mount Google Drive (for user's private af3.bin & persistent JAX XLA cache)
            log(f"[{session}] Mounting Google Drive at /content/drive ...")
            _colab_cmd(colab_bin, cfg_path, ["drivemount", "-s", session, "/content/drive"], log_fh=lf, cmd_timeout=180.0)

            # 3) Upload self-contained bundle (NEVER contains af3.bin)
            log(f"[{session}] Uploading {bundle_tar.name} ({bundle_tar.stat().st_size} B) -> {remote_bundle}")
            _colab_cmd(colab_bin, cfg_path, ["upload", "-s", session, str(bundle_tar), remote_bundle], log_fh=lf)

            # 4) Launch detached worker via SSH (fallback to exec)
            work_sub = "/content/work_af3h"
            env_map = {
                "W11_WORK_DIR": work_sub,
                "W11_OUT_TAR": remote_out_tar,
            }
            launcher_py = traj_out / f"{session}_launch.py"
            launcher_py.write_text(
                "\n".join(
                    [
                        "import os, subprocess, sys, tarfile",
                        f"os.makedirs({work_sub!r}, exist_ok=True)",
                        f"with tarfile.open({remote_bundle!r}, 'r:gz') as tf: tf.extractall({work_sub!r})",
                        f"env = os.environ.copy(); env.update({env_map!r})",
                        f"cmd = f'{{sys.executable}} -u {work_sub}/colab_af3_hall_worker.py > /content/worker.log 2>&1; echo $? > /content/.worker_rc'",
                        "subprocess.Popen(['bash', '-c', cmd], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, start_new_session=True)",
                        "print('DETACHED_LAUNCH_OK', flush=True)",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            poll_py = traj_out / f"{session}_poll.py"
            remote_steps = f"{work_sub}/run_{traj_id}/steps.jsonl"
            poll_py.write_text(
                "\n".join(
                    [
                        "import json, os, pathlib, subprocess",
                        "rc_p = pathlib.Path('/content/.worker_rc')",
                        f"st_p = pathlib.Path({remote_steps!r})",
                        "step_info = 'step=-1'",
                        "if st_p.exists():",
                        "    lines = [l for l in st_p.read_text(errors='ignore').splitlines() if l.strip()]",
                        "    if lines:",
                        "        last = json.loads(lines[-1])",
                        "        step_info = f\"step={last.get('step',-1)} J={last.get('J',0):.3f} g_min2={last.get('glycan_iptm_min2', last.get('glycan_iptm', 0)):.3f} fb={last.get('full_bare_clash_atoms',0)}\"",
                        "if rc_p.exists():",
                        "    print('WORKER_DONE rc=' + rc_p.read_text().strip() + ' ' + step_info)",
                        "else:",
                        "    proc = subprocess.run(['pgrep', '-f', 'colab_af3_hall_worker'], capture_output=True, text=True)",
                        "    wlines = pathlib.Path('/content/worker.log').read_text(errors='ignore').splitlines() if os.path.exists('/content/worker.log') else []",
                        "    tail = wlines[-1] if wlines else 'starting'",
                        "    print('WORKER_RUNNING alive=' + ('1' if proc.stdout.strip() else '0') + ' ' + step_info + ' last=' + tail[:120])",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            ssh_pub = _find_ssh_pubkey()
            if ssh_pub is not None:
                _colab_cmd(colab_bin, cfg_path, ["upload", "-s", session, str(launcher_py), f"/content/{launcher_py.name}"], log_fh=lf)
                _colab_cmd(colab_bin, cfg_path, ["upload", "-s", session, str(poll_py), f"/content/{poll_py.name}"], log_fh=lf)
                _colab_cmd(
                    colab_bin, cfg_path,
                    ["ssh", "-i", str(ssh_pub), "-s", session, "--", "python3", f"/content/{launcher_py.name}"],
                    log_fh=lf, cmd_timeout=150.0,
                )
            else:
                _colab_cmd(colab_bin, cfg_path, ["exec", "-s", session, "--timeout", "120", "-f", str(launcher_py)], log_fh=lf, cmd_timeout=150.0)

            # 5) Poll incrementally + blank-control early-kill check at step >= 80
            worker_rc: int | None = None
            consec_err = 0
            for poll_i in range(max_polls):
                time.sleep(float(poll_interval_sec))
                if ssh_pub is not None:
                    p_res = _colab_cmd(
                        colab_bin, cfg_path,
                        ["ssh", "-i", str(ssh_pub), "-s", session, "--", "python3", f"/content/{poll_py.name}"],
                        log_fh=lf, check=False, cmd_timeout=90.0,
                    )
                else:
                    p_res = _colab_cmd(
                        colab_bin, cfg_path, ["exec", "-s", session, "--timeout", "60", "-f", str(poll_py)],
                        log_fh=lf, check=False, cmd_timeout=90.0,
                    )
                if p_res.returncode != 0:
                    consec_err += 1
                    log(f"[{session}] Poll error ({consec_err}/15)...")
                    if consec_err >= 15:
                        raise RuntimeError(f"[{session}] Exceeded 15 consecutive poll failures")
                    continue
                consec_err = 0
                out_str = (p_res.stdout or "") + "\n" + (p_res.stderr or "")
                log(f"[{session}] {out_str.strip().splitlines()[-1] if out_str.strip() else 'ok'}")

                m_done = re.search(r"WORKER_DONE rc=(\d+)", out_str)
                if m_done:
                    worker_rc = int(m_done.group(1))
                    break

                # Incremental blank-control early-kill check
                if is_blank and int(meta.get("early_kill_step", 0)) > 0:
                    m_st = re.search(r"step=(\d+)", out_str)
                    if m_st and int(m_st.group(1)) >= int(meta["early_kill_step"]):
                        local_steps = traj_out / "steps.jsonl"
                        _colab_cmd(colab_bin, cfg_path, ["download", "-s", session, remote_steps, str(local_steps)], log_fh=lf, check=False)
                        if local_steps.exists():
                            should_kill, k_reason = check_blank_early_kill(
                                local_steps.read_text(encoding="utf-8", errors="ignore"),
                                is_blank_control=True,
                                kill_step=int(meta["early_kill_step"]),
                                min2_iptm_thresh=float(meta["early_kill_min2_iptm"]),
                            )
                            if should_kill:
                                early_kill_reason = k_reason
                                log(f"[{session}] {k_reason} -> terminating blank control early cleanly.")
                                worker_rc = 0
                                break

                if "alive=0" in out_str and poll_i >= 2:
                    raise RuntimeError(f"[{session}] Detached worker died unexpectedly: {out_str}")

            if worker_rc is None:
                raise RuntimeError(f"[{session}] Worker timed out after {max_polls} polls")

            # 6) Download worker log + outputs
            _colab_cmd(colab_bin, cfg_path, ["download", "-s", session, "/content/worker.log", str(traj_out / "worker.log")], log_fh=lf, check=False)
            if early_kill_reason:
                _colab_cmd(colab_bin, cfg_path, ["download", "-s", session, remote_steps, str(traj_out / "steps.jsonl")], log_fh=lf, check=False)
                return {
                    "traj_id": traj_id,
                    "session": session,
                    "status": "EARLY_KILLED",
                    "reason": early_kill_reason,
                    "gpu": chosen_gpu,
                    "host_wall_sec": round(time.time() - t0, 2),
                    "out_dir": str(traj_out),
                }
            if worker_rc != 0:
                tail_txt = (traj_out / "worker.log").read_text(encoding="utf-8", errors="ignore")[-2000:] if (traj_out / "worker.log").exists() else ""
                raise RuntimeError(f"[{session}] Worker failed (rc={worker_rc}):\n{tail_txt}")

            _colab_cmd(colab_bin, cfg_path, ["download", "-s", session, remote_out_tar, str(local_out_tar)], log_fh=lf)
            with tarfile.open(local_out_tar, "r:gz") as tf:
                tf.extractall(traj_out)
            best_p = traj_out / "best_clean_summary.json"
            if not best_p.exists():
                best_p = traj_out / "best_summary.json"
            summary = json.loads(best_p.read_text(encoding="utf-8")) if best_p.exists() else {}
            return {
                "traj_id": traj_id,
                "session": session,
                "status": "OK",
                "gpu": chosen_gpu,
                "host_wall_sec": round(time.time() - t0, 2),
                "out_dir": str(traj_out),
                "best_J": summary.get("best_J"),
                "best_clean_sequence": summary.get("best_sequence"),
            }
        finally:
            if chosen_gpu or cfg_path.exists():
                log(f"[{session}] Stopping Colab VM (mandatory cleanup)...")
                stop_proc = _colab_cmd(colab_bin, cfg_path, ["stop", "-s", session], log_fh=lf, check=False)
                lf.write(f"STOP rc={stop_proc.returncode}\n")
            if cfg_path.exists():
                cfg_path.unlink(missing_ok=True)


def run_swarm(args: argparse.Namespace) -> int:
    colab_bin = resolve_colab_bin(args.colab_bin)
    if not colab_bin.exists():
        raise FileNotFoundError(f"colab CLI not found at {colab_bin}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_pref = tuple(x.strip() for x in str(args.gpu).split(",") if x.strip())

    # Always run dry-check first before provisioning any VM
    dry = run_dry_check(
        manifest_tsv=args.manifest,
        base_config_path=args.base_config,
        sushi4_fasta=args.sushi4_fasta,
        sushi4_msa_json=args.sushi4_msa,
        full_bare_cif=args.full_bare_cif,
        out_dir=out_dir,
        steps=args.steps,
        enable_decoy_n523=args.enable_decoy_n523,
        drive_af3_path=args.drive_af3_path,
    )
    log(f"Preflight dry-check PASS: {dry['n_trajectories']} trajectories ({dry['n_seeded']} seeds + {dry['n_blank_controls']} blank controls)")

    trajs = build_phase3_trajectories(
        args.manifest,
        base_config_path=args.base_config,
        steps=args.steps,
        enable_decoy_n523=args.enable_decoy_n523,
        full_bare_cif=args.full_bare_cif,
        blank_early_kill_step=args.blank_early_kill_step,
        blank_early_kill_min2_iptm=args.blank_early_kill_min2_iptm,
        drive_af3_path=args.drive_af3_path,
        drive_jax_cache=args.drive_jax_cache,
        drive_af3_cache=args.drive_af3_cache,
        drive_mpnn_dir=args.drive_mpnn_dir,
        allow_no_mpnn=args.allow_no_mpnn,
    )
    stage_dir = out_dir / "bundles"
    bundles = {
        t["meta"]["traj_id"]: build_phase3_bundle(
            t,
            stage_dir,
            sushi4_fasta=args.sushi4_fasta,
            sushi4_msa_json=args.sushi4_msa,
            full_bare_cif=args.full_bare_cif,
            soluble_mpnn_weights=args.soluble_mpnn_weights,
        )
        for t in trajs
    }

    usage_before = query_usage(colab_bin)
    log(f"Colab CU before swarm: balance={usage_before.get('balance_cu')} active={usage_before.get('active_assignments')}")

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.max_concurrent))) as pool:
        fut_to_meta: dict[concurrent.futures.Future[dict[str, Any]], dict[str, Any]] = {}
        for idx, t in enumerate(trajs):
            tid = t["meta"]["traj_id"]
            stagger = float(idx) * float(args.stagger_sec)
            fut = pool.submit(
                run_trajectory_on_colab,
                t,
                bundle_tar=bundles[tid],
                out_dir=out_dir,
                colab_bin=colab_bin,
                gpu_preference=gpu_pref,
                stagger_sec=stagger,
            )
            fut_to_meta[fut] = t["meta"]
        for fut in concurrent.futures.as_completed(fut_to_meta):
            m = fut_to_meta[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                log(f"[{m['session_name']}] Trajectory {m['traj_id']} FAILED: {exc}")
                results.append(
                    {
                        "traj_id": m["traj_id"],
                        "session": m["session_name"],
                        "status": "FAILED",
                        "error": str(exc),
                    }
                )

    # Mandatory post-run leaked session check + CU accounting (ALWAYS runs even if some trajectories failed)
    leaked = query_sessions(colab_bin)
    usage_after = query_usage(colab_bin)
    n_failed = sum(1 for r in results if r.get("status") == "FAILED")
    summary = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total": len(results),
        "n_failed": n_failed,
        "results": sorted(results, key=lambda r: str(r.get("traj_id"))),
        "usage_before": usage_before,
        "usage_after": usage_after,
        "leaked_sessions_after": leaked,
    }
    (out_dir / "phase3_colab_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if leaked:
        log(f"WARNING: Active Colab sessions remain after swarm teardown: {leaked}")
        return 1
    if n_failed > 0:
        log(f"Swarm finished with {n_failed}/{len(results)} failed trajectory(ies). Leaked sessions=0.")
        return 1
    log(f"Swarm complete cleanly. Leaked sessions=0. Summary -> {out_dir / 'phase3_colab_summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave 11 Phase 3 Parallel Google Colab Constrained AF3H Runner.")
    ap.add_argument("--dry-check", action="store_true", help="Run CPU-only config & bundle verification (ZERO Colab VMs).")
    ap.add_argument("--run", action="store_true", help="Provision Colab VMs and run all 6 trajectories.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--base-config", type=Path, default=DEFAULT_PILOT_CONFIG)
    ap.add_argument("--sushi4-fasta", type=Path, default=DEFAULT_SUSHI4_FASTA)
    ap.add_argument("--sushi4-msa", type=Path, default=DEFAULT_SUSHI4_MSA)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--colab-bin", type=Path, default=None)
    ap.add_argument("--max-concurrent", type=int, default=3)
    ap.add_argument("--gpu", type=str, default="A100,L4,H100")
    ap.add_argument("--stagger-sec", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--enable-decoy-n523", action="store_true")
    ap.add_argument("--blank-early-kill-step", type=int, default=80)
    ap.add_argument("--blank-early-kill-min2-iptm", type=float, default=0.25)
    ap.add_argument("--drive-af3-path", type=str, default=None, help="Path to user's af3.bin on Google Drive.")
    ap.add_argument("--drive-jax-cache", type=str, default="/content/drive/MyDrive/af3_jax_cache")
    ap.add_argument("--drive-af3-cache", type=str, default="/content/drive/MyDrive/af3_cache")
    ap.add_argument("--drive-mpnn-dir", type=str, default=None)
    ap.add_argument("--allow-no-mpnn", action="store_true", help="Allow carb_blosum fallback if MPNN setup fails on VM.")
    ap.add_argument("--soluble-mpnn-weights", type=Path, default=None, help="Optional public solublempnn_v_48_020.pt to bundle.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check (zero-VM verification) or --run")
    if args.dry_check and not args.run:
        report = run_dry_check(
            manifest_tsv=args.manifest,
            base_config_path=args.base_config,
            sushi4_fasta=args.sushi4_fasta,
            sushi4_msa_json=args.sushi4_msa,
            full_bare_cif=args.full_bare_cif,
            out_dir=args.out_dir,
            steps=args.steps,
            enable_decoy_n523=args.enable_decoy_n523,
            drive_af3_path=args.drive_af3_path,
        )
        print(json.dumps(report, indent=2))
        return 0
    return run_swarm(args)


if __name__ == "__main__":
    raise SystemExit(main())
