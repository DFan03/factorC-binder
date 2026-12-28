#!/usr/bin/env python3
"""Self-contained Google Colab remote GPU worker for Wave 10 Module 2 (Sushi3-4-5 Crop RFD4 + 994-aa full_bare 0-clash + SolubleMPNN)."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import zlib
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content")
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-m2] {msg}", flush=True)


def run_cmd(
    cmd: list[str] | str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env["MPLBACKEND"] = "Agg"
    if env:
        merged_env.update(env)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=merged_env, text=True, capture_output=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text((proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""), encoding="utf-8")
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-2500:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}\n{tail}")
    return proc


def detect_gpu_vram_mib() -> tuple[str, int]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return ("UNKNOWN", 0)
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    return (parts[0], int(float(parts[1])))


def setup_environments(work_dir: Path) -> dict[str, Path]:
    tools = Path("/content/tools")
    envs = Path("/content/envs")
    weights = Path("/content/weights")
    logs = work_dir / "logs"
    tools.mkdir(parents=True, exist_ok=True)
    envs.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    log("Installing uv...")
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], log_path=logs / "install_uv.log")
    uv_cmd = [sys.executable, "-m", "uv"]

    rfd4_dir = tools / "rfd4_proteina"
    rfd4_env = envs / "rfd4"
    if not rfd4_dir.exists():
        log("Cloning RFD4-Proteina v0.0.3...")
        run_cmd(
            ["git", "clone", "--depth", "1", "--branch", "v0.0.3", "https://github.com/RosettaCommons/RFD4-Proteina.git", str(rfd4_dir)],
            log_path=logs / "clone_rfd4.log",
        )
    if not (rfd4_env / "bin" / "rfd4-generate").exists():
        log("Creating /content/envs/rfd4 (Python 3.12)...")
        run_cmd([*uv_cmd, "venv", str(rfd4_env), "--python", "3.12"], log_path=logs / "venv_rfd4.log")
        rfd4_py = str(rfd4_env / "bin" / "python")
        try:
            run_cmd(
                [
                    *uv_cmd, "pip", "install", "--python", rfd4_py,
                    "--no-sources", "--torch-backend", "cu126",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                    "--index-strategy", "unsafe-best-match",
                    "-e", ".[all-cuda12]",
                ],
                cwd=rfd4_dir,
                log_path=logs / "install_rfd4.log",
            )
        except RuntimeError:
            log("all-cuda12 extra failed, falling back to core RFD4 + cu126...")
            run_cmd(
                [
                    *uv_cmd, "pip", "install", "--python", rfd4_py,
                    "--torch-backend", "cu126",
                    "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                    "--index-strategy", "unsafe-best-match",
                    "-e", ".",
                ],
                cwd=rfd4_dir,
                log_path=logs / "install_rfd4_fallback.log",
            )

    mpnn_dir = tools / "LigandMPNN"
    mpnn_env = envs / "mpnn"
    if not mpnn_dir.exists():
        log("Cloning LigandMPNN + downloading model params...")
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/dauparas/LigandMPNN.git", str(mpnn_dir)], log_path=logs / "clone_mpnn.log")
        run_cmd(["bash", "get_model_params.sh", "./model_params"], cwd=mpnn_dir, log_path=logs / "dl_mpnn_params.log")
        for fn in mpnn_dir.rglob("*.py"):
            txt = fn.read_text(encoding="utf-8", errors="ignore")
            new_txt = txt.replace("np.int)", "int)").replace("np.bool)", "bool)").replace("np.object)", "object)")
            if new_txt != txt:
                fn.write_text(new_txt, encoding="utf-8")
    if not (mpnn_env / "bin" / "python").exists():
        log("Creating /content/envs/mpnn (Python 3.12)...")
        run_cmd([*uv_cmd, "venv", str(mpnn_env), "--python", "3.12"], log_path=logs / "venv_mpnn.log")
        mpnn_py = str(mpnn_env / "bin" / "python")
        run_cmd([*uv_cmd, "pip", "install", "--python", mpnn_py, "torch==2.7.0", "--index-url", "https://download.pytorch.org/whl/cu126"], log_path=logs / "install_mpnn_torch.log")
        run_cmd([*uv_cmd, "pip", "install", "--python", mpnn_py, "numpy<2", "scipy", "prody", "ml-collections", "dm-tree"], log_path=logs / "install_mpnn_deps.log")

    return {
        "rfd4_dir": rfd4_dir,
        "rfd4_gen": rfd4_env / "bin" / "rfd4-generate",
        "rfd4_data": weights / "rfd4_data_path",
        "mpnn_dir": mpnn_dir,
        "mpnn_py": mpnn_env / "bin" / "python",
    }


TARGET_CHAIN_POOL = "ACDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def _read_pdb_chain_seqs(pdb_path: Path) -> list[tuple[str, str]]:
    """Return ordered `(chain_id, seq1)` pairs in first-appearance order from a PDB file."""
    if not pdb_path.exists():
        return []
    chain_order: list[str] = []
    res_by_chain: dict[str, dict[int, str]] = {}
    for raw in pdb_path.read_text(encoding="utf-8").splitlines():
        if not raw.startswith("ATOM  "):
            continue
        ch = raw[21].strip() or "A"
        resnum = int(raw[22:26])
        comp = raw[17:20].strip().upper()
        if ch not in res_by_chain:
            chain_order.append(ch)
            res_by_chain[ch] = {}
        res_by_chain[ch].setdefault(resnum, _AA3_TO_1.get(comp, "X"))
    return [
        (ch, "".join(res_by_chain[ch][r] for r in sorted(res_by_chain[ch])))
        for ch in chain_order
    ]


def _resolve_mpnn_binder_chain_index(
    recs: list[tuple[str, str]],
    *,
    binder_len: int,
    pdb_path: Path | None = None,
) -> int:
    """Identify the 0-based colon-separated chain index of redesigned binder Chain `B` in LigandMPNN `.fa`."""
    if not recs:
        return 0
    native_parts = [p.strip() for p in recs[0][1].split(":") if p.strip()]
    if not native_parts:
        return 0
    sample_parts = [[p.strip() for p in seq_all.split(":") if p.strip()] for _, seq_all in recs[1:]]

    # 1. Exact native sequence alignment against PDB chain order (appearance order or alphabetical)
    pdb_chains = _read_pdb_chain_seqs(pdb_path) if pdb_path is not None else []
    if pdb_chains and len(pdb_chains) == len(native_parts):
        for cand_order in (pdb_chains, sorted(pdb_chains, key=lambda x: x[0])):
            if [seq for _, seq in cand_order] == native_parts:
                for i, (ch, seq) in enumerate(cand_order):
                    if ch == "B" and len(seq) == binder_len:
                        return i

    # 2. Redesigned-chain diff detection (only Chain B is in --redesigned_residues; immune to length collisions)
    diff_counts: list[tuple[int, int]] = []
    for i, nat in enumerate(native_parts):
        if len(nat) != binder_len:
            continue
        n_diff = sum(1 for sp in sample_parts if i < len(sp) and sp[i] != nat)
        if n_diff > 0:
            diff_counts.append((n_diff, i))
    if diff_counts:
        diff_counts.sort(key=lambda x: (-x[0], x[1]))
        return diff_counts[0][1]

    # 3. PDB chain-length match (appearance order or alphabetical)
    if pdb_chains and len(pdb_chains) == len(native_parts):
        nat_lens = [len(p) for p in native_parts]
        for cand_order in (pdb_chains, sorted(pdb_chains, key=lambda x: x[0])):
            if [len(seq) for _, seq in cand_order] == nat_lens:
                for i, (ch, seq) in enumerate(cand_order):
                    if ch == "B" and len(seq) == binder_len:
                        return i

    # 4. Unique length match fallback
    len_matches = [i for i, p in enumerate(native_parts) if len(p) == binder_len]
    if len(len_matches) == 1:
        return len_matches[0]
    if len_matches:
        return len_matches[-1]
    return 1 if len(native_parts) >= 2 else len(native_parts) - 1


def _parse_soluble_mpnn_fasta(
    fa_path: Path,
    *,
    out_dir: Path,
    pdb_path: Path,
    binder_len: int,
) -> list[dict[str, Any]]:
    """Parse LigandMPNN/SolubleMPNN multi-chain `.fa` output and extract redesigned Chain `B` records."""
    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in fa_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr, buf = ln[1:], []
        else:
            buf.append(ln)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))

    if len(recs) <= 1:
        return []

    b_idx = _resolve_mpnn_binder_chain_index(recs, binder_len=binder_len, pdb_path=pdb_path)
    out: list[dict[str, Any]] = []
    for idx, (h, seq_all) in enumerate(recs[1:], 1):
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        conf = float(m.group(1)) if m else 0.0
        parts = [p.strip() for p in seq_all.split(":") if p.strip()]
        if not parts:
            continue
        if 0 <= b_idx < len(parts):
            b_seq = parts[b_idx]
        else:
            b_seq = next((p for p in parts if len(p) == binder_len), parts[1] if len(parts) >= 2 else parts[-1])
        m_id = re.search(r"id=(\d+)", h)
        sid = int(m_id.group(1)) if m_id else idx
        cand_packed = out_dir / "packed" / f"{pdb_path.stem}_packed_{sid}_1.pdb"
        cand_bb = out_dir / "backbones" / f"{pdb_path.stem}_{sid}.pdb"
        packed_p = cand_packed if cand_packed.exists() else (cand_bb if cand_bb.exists() else pdb_path)
        out.append({"conf": conf, "sequence": b_seq, "struct_pdb": str(packed_p)})
    out.sort(key=lambda x: -float(x["conf"]))
    return out


def _run_soluble_mpnn(
    *,
    mpnn_py: Path,
    mpnn_dir: Path,
    pdb_path: Path,
    out_dir: Path,
    binder_len: int,
    seed: int,
    bias_aa: str = "C:-100,P:-100,A:-0.5",
    n_samples: int = 12,
    sol_ckpt: Path | str | None = None,
    sc_ckpt: Path | str | None = None,
) -> list[dict[str, Any]]:
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        red = " ".join(f"B{i}" for i in range(1, binder_len + 1))
        sol_ckpt_arg = str(sol_ckpt) if sol_ckpt is not None else "./model_params/solublempnn_v_48_020.pt"
        sc_ckpt_path = Path(sc_ckpt) if sc_ckpt is not None else (mpnn_dir / "model_params" / "ligandmpnn_sc_v_32_002_16.pt")
        cmd = [
            str(mpnn_py), "run.py",
            "--model_type", "soluble_mpnn",
            "--checkpoint_soluble_mpnn", sol_ckpt_arg,
            "--seed", str(seed),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", bias_aa,
            "--number_of_batches", str(max(1, n_samples // 4)),
            "--batch_size", "4",
            "--temperature", "0.15",
        ]
        if sc_ckpt_path.exists():
            cmd.extend(["--pack_side_chains", "1", "--checkpoint_path_sc", str(sc_ckpt_path), "--number_of_packs_per_design", "1"])
        run_cmd(cmd, cwd=mpnn_dir, env={"OMP_NUM_THREADS": "4"})

    return _parse_soluble_mpnn_fasta(fa, out_dir=out_dir, pdb_path=pdb_path, binder_len=binder_len)


def _split_discontinuous_target_segments(a_atoms: list[dict[str, Any]]) -> list[list[int]]:
    """Split Chain A residues into contiguous bonded segments (`resnum` gaps or peptide-bond breaks)."""
    by_res: dict[int, dict[str, Any]] = {}
    for a in a_atoms:
        rn = int(a["resnum"])
        an = str(a["atom"]).strip()
        slot = by_res.setdefault(rn, {})
        if an in ("N", "CA", "C"):
            slot[an] = tuple(float(v) for v in a["xyz"])
    res_sorted = sorted(by_res)
    if not res_sorted:
        return []

    segments: list[list[int]] = [[res_sorted[0]]]
    for rn in res_sorted[1:]:
        prev = segments[-1][-1]
        is_break = rn != prev + 1
        if not is_break:
            prev_bb = by_res[prev]
            cur_bb = by_res[rn]
            if "C" in prev_bb and "N" in cur_bb:
                is_break = math.dist(prev_bb["C"], cur_bb["N"]) > 2.5
            elif "CA" in prev_bb and "CA" in cur_bb:
                is_break = math.dist(prev_bb["CA"], cur_bb["CA"]) > 6.5
        if is_break:
            segments.append([rn])
        else:
            segments[-1].append(rn)
    return segments


def _write_clean_m2_pdb(cc: Any, cif_path: Path, out_pdb: Path) -> tuple[str, int]:
    """Write SolubleMPNN-ready M2 PDB with discontinuous target segments split into `A, C, D, ...` + `TER` and binder on `B`."""
    atoms = cc.parse_struct_heavy_atoms(cif_path)
    a_atoms = [a for a in atoms if str(a["chain"]) == "A"]
    b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
    a_by_res: dict[int, list[dict[str, Any]]] = {}
    for a in a_atoms:
        a_by_res.setdefault(int(a["resnum"]), []).append(a)
    segments = _split_discontinuous_target_segments(a_atoms)
    if len(segments) > len(TARGET_CHAIN_POOL):
        raise ValueError(
            f"Too many discontinuous target segments ({len(segments)}) for PDB chain pool ({len(TARGET_CHAIN_POOL)})"
        )

    b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
    b_remap = {old: idx for idx, old in enumerate(b_res_old, 1)}
    self_seq = cc.extract_chain_seq(b_atoms, "B")

    lines: list[str] = []
    serial = 1
    for seg_idx, seg_res in enumerate(segments):
        ch_id = TARGET_CHAIN_POOL[seg_idx]
        last_comp = "UNK"
        for new_res, old_res in enumerate(seg_res, 1):
            for a in a_by_res[old_res]:
                last_comp = str(a["comp"]).strip()[:3]
                lines.append(
                    cc.format_pdb_line(
                        serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id=ch_id,
                        res_seq=new_res, xyz=a["xyz"], element=a["el"], record="ATOM",
                    )
                )
                serial += 1
        lines.append(f"TER   {serial:5d}      {last_comp:>3s} {ch_id}{len(seg_res):4d}")
        serial += 1

    if b_atoms:
        b_by_res: dict[int, list[dict[str, Any]]] = {}
        for a in b_atoms:
            b_by_res.setdefault(int(a["resnum"]), []).append(a)
        last_b_comp = "UNK"
        for old_res in b_res_old:
            new_res = b_remap[old_res]
            for a in b_by_res[old_res]:
                last_b_comp = str(a["comp"]).strip()[:3]
                lines.append(
                    cc.format_pdb_line(
                        serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id="B",
                        res_seq=new_res, xyz=a["xyz"], element=a["el"], record="ATOM",
                    )
                )
                serial += 1
        lines.append(f"TER   {serial:5d}      {last_b_comp:>3s} B{len(b_res_old):4d}")
        serial += 1

    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return self_seq, len(b_res_old)


def evaluate_m2_gate_flags(
    ev: dict[str, Any],
    glob: dict[str, Any],
    *,
    min_sushi4_bsa: float = 1100.0,
) -> dict[str, int]:
    """Evaluate pre-AF3 M2 hard gates including `sushi4_bsa >= min_sushi4_bsa` (A^2)."""
    fb_ok = int(int(ev["full_bare_clash_25A"]) == 0 and int(ev["full_bare_clash_3A"]) <= 2)
    gly_ok = int(int(ev["a3g3f_glycan_clash_3A"]) == 0 and float(ev["min_dist_n624_nd2"]) >= 8.0)
    glob_ok = int(glob["globularity_ok"]) == 1
    bsa_ok = int(float(ev.get("sushi4_bsa", 0.0)) >= float(min_sushi4_bsa))
    m2_pass = int(fb_ok == 1 and gly_ok == 1 and int(ev["directed_term_ok"]) == 1 and glob_ok and bsa_ok == 1)
    retain_bb = int(glob_ok and bsa_ok == 1 and (fb_ok == 1 or (int(ev["full_bare_clash_3A"]) <= 3 and gly_ok == 1)))
    return {
        "full_bare_ok": fb_ok,
        "glycan_clear_ok": gly_ok,
        "sushi4_bsa_ok": bsa_ok,
        "m2_gates_pass": m2_pass,
        "m2_shortlist_keep": retain_bb,
    }


def main() -> int:
    t_start = time.time()
    input_tar = Path(os.environ.get("W10_INPUT_TAR", "/content/m2_inputs.tar.gz"))
    out_tar = Path(os.environ.get("W10_OUT_TAR", "/content/m2_dry_out.tar.gz"))
    seed_base = int(os.environ.get("W10_SEED", "2001"))
    n_m2 = int(os.environ.get("W10_N_M2", "30"))
    shard_tag = os.environ.get("W10_SHARD_TAG", "").strip()
    id_prefix = f"{shard_tag}_" if shard_tag else ""
    crop_name = os.environ.get("W10_CROP_CIF", "m2_sushi345_crop.cif")
    max_dterm = float(os.environ.get("W10_M2_MAX_DTERM", "28.0"))
    min_trasa = float(os.environ.get("W10_M2_MIN_TRASA", "0.40"))
    min_sushi4_bsa = float(os.environ.get("W10_M2_MIN_SUSHI4_BSA", "1100.0"))

    work_dir = Path("/content/work_m2")
    work_dir.mkdir(parents=True, exist_ok=True)
    if input_tar.exists():
        log(f"Extracting {input_tar} -> {work_dir}")
        with tarfile.open(input_tar, "r:gz") as tf:
            tf.extractall(work_dir)
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))

    import colab_common as cc  # noqa: E402

    gpu_name, vram_mib = detect_gpu_vram_mib()
    log(f"GPU: {gpu_name} ({vram_mib} MiB)")
    paths = setup_environments(work_dir)
    paths["rfd4_data"].mkdir(parents=True, exist_ok=True)

    inputs_dir = work_dir / "inputs"
    crop_cif = inputs_dir / crop_name
    full_bare_cif = inputs_dir / "full_bare_model.cif"
    arm2_cif = inputs_dir / "arm2_a3g3f_model.cif"
    logs_dir = work_dir / "logs"

    spec_yaml = work_dir / "m2_sushi345_crop_spec.yaml"
    spec_yaml.write_text(f"m2_sushi345:\n  input: {crop_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

    # 1. RFD4 Generation on Sushi3-4-5 crop (safe batch size for 336 tokens)
    t_gen0 = time.time()
    gen_dir = work_dir / "gen_rfd4"
    gen_dir.mkdir(parents=True, exist_ok=True)
    bs_try = 4 if vram_mib >= 35000 else 2
    for bs in (bs_try, 1):
        out_sub = gen_dir if bs == bs_try else (work_dir / "gen_rfd4_bs1")
        out_sub.mkdir(parents=True, exist_ok=True)
        log(f"Running RFD4 M2 on Sushi3-4-5 crop: num_replicates={n_m2}, batch_size={bs}, seed={seed_base}")
        try:
            run_cmd(
                [
                    str(paths["rfd4_gen"]),
                    f"inputs={spec_yaml}",
                    f"num_replicates={n_m2}",
                    f"batch_size={min(bs, n_m2)}",
                    f"seed={seed_base}",
                    "run_name_=w10_colab_m2_s345",
                    f"out_dir={out_sub}",
                    "recycle_strategy=thinking_medium",
                    "compile_lengths=null",
                    "~metrics",
                ],
                cwd=paths["rfd4_dir"],
                env={"DATA_PATH": str(paths["rfd4_data"]), "WANDB_MODE": "disabled"},
                log_path=logs_dir / f"rfd4_m2_bs{bs}.log",
            )
            gen_dir = out_sub
            break
        except RuntimeError as exc:
            if bs == 1 or ("out of memory" not in str(exc).lower() and "cuda" not in str(exc).lower()):
                raise
            log("RFD4 M2 hit OOM at batch_size>1; retrying with batch_size=1...")
    gen_sec = time.time() - t_gen0

    # 2. 994-aa full_bare 0-clash + N624 min_dist >= 8 A + directed terminus gates
    cifs = sorted((gen_dir / "inference_samples").rglob("*_generated.cif")) if (gen_dir / "inference_samples").exists() else []
    log(f"Collected {len(cifs)} M2 generated CIFs; running 994-aa full_bare + terminus gates...")
    full_bare_atoms = cc.parse_struct_heavy_atoms(full_bare_cif)
    arm2_atoms = cc.parse_struct_heavy_atoms(arm2_cif)

    gate_rows: list[dict[str, Any]] = []
    passing_pdbs_dir = work_dir / "passing_pdbs"
    passing_pdbs_dir.mkdir(parents=True, exist_ok=True)

    for idx, cif_p in enumerate(cifs, 1):
        bb_id = f"{id_prefix}m2_s345_{idx:03d}"
        clean_pdb = work_dir / "mpnn_in" / f"{bb_id}.pdb"
        self_seq, b_len = _write_clean_m2_pdb(cc, cif_p, clean_pdb)
        holo_atoms = cc.parse_struct_heavy_atoms(cif_p)
        glob = cc.compute_globularity_metrics(holo_atoms, chain_id="B")
        ev = cc.evaluate_m2_full_bare_and_terminus(
            holo_atoms, full_bare_atoms, arm2_atoms,
            hv_cutoff=3.0, max_d_term_glycent=max_dterm, min_term_rasa=min_trasa,
        )

        flags = evaluate_m2_gate_flags(ev, glob, min_sushi4_bsa=min_sushi4_bsa)
        retain_bb = flags["m2_shortlist_keep"]

        row = {
            **cc.make_lineage_fields(
                module_role="M2", parent_backbone_id=bb_id, sequence_track="rfd4_raw",
                oracle_seed=seed_base, seq=self_seq,
            ),
            "binder_len": b_len,
            "raw_cif": str(cif_p),
            "complex_pdb": str(clean_pdb),
            **glob,
            **ev,
            **flags,
        }
        gate_rows.append(row)
        if retain_bb == 1:
            shutil.copy2(clean_pdb, passing_pdbs_dir / f"{bb_id}.pdb")

    def _m2_priority(x: dict[str, Any]) -> tuple[Any, ...]:
        fb = int(x["full_bare_ok"])
        gl = int(x["glycan_clear_ok"])
        c30 = int(x["full_bare_clash_3A"])
        if int(x["m2_gates_pass"]) == 1:
            tier = 0
        elif fb == 1 and gl == 1:
            tier = 1
        elif fb == 1:
            tier = 2
        elif c30 <= 3 and gl == 1:
            tier = 3
        else:
            tier = 4
        return (
            tier,
            -int(x.get("sushi4_bsa_ok", 0)),
            -int(x["directed_term_ok"]),
            int(x["full_bare_clash_25A"]),
            c30,
            int(x["a3g3f_glycan_clash_3A"]),
            -float(x.get("sushi4_bsa", 0.0)),
            float(x["d_term_glycent"]),
        )

    gate_rows.sort(key=_m2_priority)
    cc.write_lineage_tsv(work_dir / "m2_gates.tsv", gate_rows)
    shortlist = [x for x in gate_rows if int(x.get("m2_shortlist_keep", 0)) == 1][:20]
    if not shortlist:
        shortlist = gate_rows[:10]
    cc.write_lineage_tsv(work_dir / "m2_shortlist.tsv", shortlist)

    # 3. SolubleMPNN on top <= 20 survivors (0 C/P/seq, Ala <= 25%)
    sol_rows: list[dict[str, Any]] = []
    for r in shortlist:
        bb_id = str(r["parent_backbone_id"])
        b_len = int(r["binder_len"])
        pdb_p = Path(r["complex_pdb"])
        retain_sol = int(r.get("m2_shortlist_keep", 0)) == 1
        s_seed = zlib.crc32(f"m2_{bb_id}".encode()) % 100000
        cands = _run_soluble_mpnn(
            mpnn_py=paths["mpnn_py"], mpnn_dir=paths["mpnn_dir"], pdb_path=pdb_p,
            out_dir=work_dir / "solmpnn_out" / bb_id, binder_len=b_len, seed=s_seed,
        )
        kept = 0
        seen: set[str] = set()
        for bias_try, cand_list in (("C:-100,P:-100,A:-0.5", cands), ("C:-100,P:-100,A:-0.8,N:-2.5", [])):
            if bias_try != "C:-100,P:-100,A:-0.5" and kept < 2:
                cand_list = _run_soluble_mpnn(
                    mpnn_py=paths["mpnn_py"], mpnn_dir=paths["mpnn_dir"], pdb_path=pdb_p,
                    out_dir=work_dir / "solmpnn_out" / f"{bb_id}_resc", binder_len=b_len,
                    seed=s_seed + 1, bias_aa=bias_try,
                )
            for c in cand_list:
                seq = str(c["sequence"]).strip().upper()
                if len(seq) != b_len or seq in seen:
                    continue
                hyg = cc.count_seq_hygiene(seq)
                if hyg["hygiene_000_ok"] != 1 or hyg["ala_frac"] > 0.25:
                    continue
                seen.add(seq)
                kept += 1
                sol_p = Path(c["struct_pdb"])
                rel_sol = ""
                if retain_sol and sol_p.exists():
                    dst_sol = passing_pdbs_dir / f"{bb_id}_sol{kept}.pdb"
                    shutil.copy2(sol_p, dst_sol)
                    rel_sol = f"passing_pdbs/{dst_sol.name}"
                sol_rows.append(
                    {
                        **r,
                        **cc.make_lineage_fields(
                            module_role="M2", parent_backbone_id=bb_id, sequence_track="soluble_mpnn",
                            oracle_seed=s_seed, seq=seq,
                        ),
                        "design_id": f"{bb_id}_sol{kept}",
                        "sequence": seq,
                        "mpnn_conf": round(float(c["conf"]), 4),
                        "ala_frac": hyg["ala_frac"],
                        "struct_pdb": str(sol_p),
                        "rel_pdb_path": rel_sol,
                    }
                )
                if kept >= 2:
                    break
    cc.write_lineage_tsv(work_dir / "m2_solmpnn.tsv", sol_rows)

    fb_clashes = [int(x["full_bare_clash_3A"]) for x in gate_rows]
    summary = {
        "track": "M2",
        "gpu": gpu_name,
        "vram_mib": vram_mib,
        "wall_sec": round(time.time() - t_start, 2),
        "gen_wall_sec": round(gen_sec, 2),
        "n_generated": len(gate_rows),
        "n_full_bare_0clash": sum(1 for x in gate_rows if int(x["full_bare_ok"]) == 1),
        "n_glycan_clear_ok": sum(1 for x in gate_rows if int(x["glycan_clear_ok"]) == 1),
        "n_directed_term_ok": sum(1 for x in gate_rows if int(x["directed_term_ok"]) == 1),
        "n_sushi4_bsa_ok": sum(1 for x in gate_rows if int(x.get("sushi4_bsa_ok", 0)) == 1),
        "n_m2_gates_pass": sum(1 for x in gate_rows if int(x["m2_gates_pass"]) == 1),
        "min_full_bare_clash_3A": min(fb_clashes) if fb_clashes else None,
        "median_full_bare_clash_3A": sorted(fb_clashes)[len(fb_clashes) // 2] if fb_clashes else None,
        "max_full_bare_clash_3A": max(fb_clashes) if fb_clashes else None,
        "n_solmpnn_seqs": len(sol_rows),
    }
    (work_dir / "m2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"M2 summary: {json.dumps(summary)}")

    with tarfile.open(out_tar, "w:gz") as tf:
        for fn in ("m2_gates.tsv", "m2_shortlist.tsv", "m2_solmpnn.tsv", "m2_summary.json"):
            p = work_dir / fn
            if p.exists():
                tf.add(p, arcname=fn)
        if passing_pdbs_dir.exists():
            tf.add(passing_pdbs_dir, arcname="passing_pdbs")
        if logs_dir.exists():
            tf.add(logs_dir, arcname="logs")
    log(f"Packaged {out_tar} ({out_tar.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
