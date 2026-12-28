#!/usr/bin/env python3
"""Self-contained Google Colab 2-Track GPU Worker for Wave 11 Option C Stage C1.

Open-source stack ONLY (ZERO proprietary af3.bin, ZERO drivemount):
  - RFD4-Proteina v0.0.3 (BSD-3 HF weights)
  - Track C1-DI (48 BBs, 70-95 aa):        SolubleMPNN (`--model_type soluble_mpnn`, 0 Cys / 0 Pro / 0 sequon)
  - Track C1-Composite (64 BBs, 105-130 aa): LigandMPNN (`--model_type ligand_mpnn --ligand_mpnn_use_atom_context 1`,
                                             preserving all 12 A3G3F sugar HETATM atoms, 0 Cys / 0 Pro / 0 sequon)
  - Open AF2 monomer (ColabDesign af2_monomer_ptm): apo_pLDDT >= 88.0 & apo_ca_rmsd <= 1.2 A vs RFD4 backbone.

Outputs `<out_dir>/optionC_worker_designs.json` + generated backbone CIFs + apo PDBs for local post-pull
`score_optionc_m2_backbone` / `score_optionc_composite_backbone` / `filter_optionc_candidates` verification.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SEQUON_RE = re.compile(r"(?=N[^P][ST])")
POLY_DE_RE = re.compile(r"[DE]{4,}")
A3G3F_CHAINS = frozenset("CDEFGHIJKLMN")
CA_CHAINS = frozenset("O")
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-optC] {msg}", flush=True)


def is_hygiene_000(seq: str) -> bool:
    s = seq.strip().upper()
    return bool(s) and ("C" not in s) and ("P" not in s) and (SEQUON_RE.search(s) is None)


def has_poly_de_outside_site(seq: str, fixed_positions_1based: set[int] | list[int] = ()) -> bool:
    """Return True if `seq` contains >= 4 consecutive D/E residues outside the fixed Ca2+ site."""
    fixed_0 = {int(p) - 1 for p in fixed_positions_1based}
    masked = "".join("X" if i in fixed_0 else ch for i, ch in enumerate(seq.strip().upper()))
    return POLY_DE_RE.search(masked) is not None


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
    heartbeat_s: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    merged["MPLBACKEND"] = "Agg"
    if env:
        merged.update(env)
    tag = log_path.name if log_path is not None else Path(cmd[0]).name
    t0 = time.time()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, env=merged, stdout=lf, stderr=subprocess.STDOUT)
            while True:
                try:
                    rc = p.wait(timeout=heartbeat_s)
                    break
                except subprocess.TimeoutExpired:
                    log(f"[heartbeat] {tag} elapsed={int(time.time() - t0)}s")
        out_txt = log_path.read_text(encoding="utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(f"Command failed (rc={rc}): {cmd}\n{out_txt[-2500:]}")
        return subprocess.CompletedProcess(cmd, rc, stdout=out_txt, stderr="")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=merged, text=True, capture_output=True)
    if proc.returncode != 0:
        tail = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-2500:]
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {cmd}\n{tail}")
    return proc


def build_rfd4_cmd(
    *,
    rfd4_gen: Path | str,
    spec_yaml: Path | str,
    num_replicates: int,
    batch_size: int,
    seed: int,
    run_name: str,
    out_dir: Path | str,
) -> list[str]:
    """Build exact RFD4-Proteina v0.0.3 `rfd4-generate` CLI command."""
    return [
        str(rfd4_gen),
        f"inputs={spec_yaml}",
        f"num_replicates={int(num_replicates)}",
        f"batch_size={min(int(batch_size), int(num_replicates))}",
        f"seed={int(seed)}",
        f"run_name_={run_name}",
        f"out_dir={out_dir}",
        "recycle_strategy=thinking_medium",
        "compile_lengths=null",
        "~metrics",
    ]


def build_mpnn_cmd(
    track: str,
    *,
    mpnn_py: Path | str,
    pdb_path: Path | str,
    out_folder: Path | str,
    binder_len: int,
    seed: int,
    n_samples: int = 8,
    temperature: float = 0.15,
    fixed_positions_1based: list[int] | tuple[int, ...] = (),
) -> list[str]:
    """Build exact MPNN CLI command per track:
      - `di`:        SolubleMPNN (`--model_type soluble_mpnn`, 0 Cys / 0 Pro)
      - `composite`: LigandMPNN  (`--model_type ligand_mpnn --ligand_mpnn_use_atom_context 1`, 0 Cys / 0 Pro)
      - `ca2`:       LigandMPNN  (`--model_type ligand_mpnn --ligand_mpnn_use_atom_context 1`,
                                  preserving fixed 4-5 Ca2+ ligand residues, avoiding poly-D/E outside site, 0 Cys / 0 Pro)
    """
    tr = str(track).strip().lower()
    fixed_set = {int(p) for p in fixed_positions_1based if 1 <= int(p) <= int(binder_len)}
    red_list = [f"B{i}" for i in range(1, int(binder_len) + 1) if i not in fixed_set]
    red = " ".join(red_list)
    n_batches = max(1, (int(n_samples) + 3) // 4)
    if tr == "di":
        return [
            str(mpnn_py), "run.py",
            "--model_type", "soluble_mpnn",
            "--checkpoint_soluble_mpnn", "./model_params/solublempnn_v_48_020.pt",
            "--seed", str(int(seed)),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_folder),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", "C:-100,P:-100,A:-0.5",
            "--number_of_batches", str(n_batches),
            "--batch_size", "4",
            "--temperature", str(float(temperature)),
        ]
    if tr == "composite":
        return [
            str(mpnn_py), "run.py",
            "--model_type", "ligand_mpnn",
            "--checkpoint_ligand_mpnn", "./model_params/ligandmpnn_v_32_010_25.pt",
            "--ligand_mpnn_use_atom_context", "1",
            "--ligand_mpnn_use_side_chain_context", "1",
            "--seed", str(int(seed)),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_folder),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", "C:-100,P:-100,W:0.6,Y:0.4,A:-0.4",
            "--number_of_batches", str(n_batches),
            "--batch_size", "4",
            "--temperature", str(float(temperature)),
        ]
    if tr == "ca2":
        cmd = [
            str(mpnn_py), "run.py",
            "--model_type", "ligand_mpnn",
            "--checkpoint_ligand_mpnn", "./model_params/ligandmpnn_v_32_010_25.pt",
            "--ligand_mpnn_use_atom_context", "1",
            "--ligand_mpnn_use_side_chain_context", "1",
            "--seed", str(int(seed)),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_folder),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", "C:-100,P:-100,D:-0.3,E:-0.3,W:0.4,Y:0.3",
            "--number_of_batches", str(n_batches),
            "--batch_size", "4",
            "--temperature", str(float(temperature)),
        ]
        if fixed_set:
            cmd.extend(["--fixed_residues", " ".join(f"B{i}" for i in sorted(fixed_set))])
        return cmd
    raise ValueError(f"Unknown Option C track {track!r}; expected 'di', 'composite', or 'ca2'")


def setup_environments(work_dir: Path) -> dict[str, Path]:
    """Install open-source RFD4-Proteina v0.0.3, LigandMPNN (soluble+ligand weights), and open ColabDesign AF2."""
    tools = Path("/content/tools")
    envs = Path("/content/envs")
    weights = Path("/content/weights")
    logs = work_dir / "logs"
    for d in (tools, envs, weights, logs):
        d.mkdir(parents=True, exist_ok=True)

    run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], log_path=logs / "install_uv.log")
    uv = [sys.executable, "-m", "uv"]

    # 1. RFD4-Proteina v0.0.3
    rfd4_dir = tools / "rfd4_proteina"
    rfd4_env = envs / "rfd4"
    if not rfd4_dir.exists():
        log("Cloning RFD4-Proteina v0.0.3...")
        run_cmd(
            ["git", "clone", "--depth", "1", "--branch", "v0.0.3", "https://github.com/RosettaCommons/RFD4-Proteina.git", str(rfd4_dir)],
            log_path=logs / "clone_rfd4.log",
        )
    if not (rfd4_env / "bin" / "rfd4-generate").exists():
        run_cmd([*uv, "venv", str(rfd4_env), "--python", "3.12"], log_path=logs / "venv_rfd4.log")
        rfd4_py = str(rfd4_env / "bin" / "python")
        try:
            run_cmd(
                [*uv, "pip", "install", "--python", rfd4_py, "--no-sources", "--torch-backend", "cu126",
                 "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                 "--index-strategy", "unsafe-best-match", "-e", ".[all-cuda12]"],
                cwd=rfd4_dir, log_path=logs / "install_rfd4.log",
            )
        except RuntimeError:
            run_cmd(
                [*uv, "pip", "install", "--python", rfd4_py, "--torch-backend", "cu126",
                 "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                 "--index-strategy", "unsafe-best-match", "-e", "."],
                cwd=rfd4_dir, log_path=logs / "install_rfd4_fallback.log",
            )

    # 2. LigandMPNN (both SolubleMPNN & LigandMPNN checkpoints)
    mpnn_dir = tools / "LigandMPNN"
    mpnn_env = envs / "mpnn"
    if not mpnn_dir.exists():
        log("Cloning LigandMPNN + downloading model params...")
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/dauparas/LigandMPNN.git", str(mpnn_dir)], log_path=logs / "clone_mpnn.log")
        run_cmd(["bash", "get_model_params.sh", "./model_params"], cwd=mpnn_dir, log_path=logs / "dl_mpnn_params.log")
        for fn in mpnn_dir.rglob("*.py"):
            txt = fn.read_text(encoding="utf-8", errors="ignore")
            nt = txt.replace("np.int)", "int)").replace("np.bool)", "bool)").replace("np.object)", "object)")
            if nt != txt:
                fn.write_text(nt, encoding="utf-8")
    if not (mpnn_env / "bin" / "python").exists():
        run_cmd([*uv, "venv", str(mpnn_env), "--python", "3.12"], log_path=logs / "venv_mpnn.log")
        mpnn_py = str(mpnn_env / "bin" / "python")
        run_cmd([*uv, "pip", "install", "--python", mpnn_py, "torch==2.7.0", "--index-url", "https://download.pytorch.org/whl/cu126"], log_path=logs / "install_mpnn_torch.log")
        run_cmd([*uv, "pip", "install", "--python", mpnn_py, "numpy<2", "scipy", "prody", "ml-collections", "dm-tree"], log_path=logs / "install_mpnn_deps.log")

    # 3. Open AF2 monomer (ColabDesign, open weights, ZERO af3.bin)
    af2_env = envs / "af2"
    if not (af2_env / "bin" / "python").exists():
        log("Installing open ColabDesign AF2 monomer validator...")
        run_cmd([*uv, "venv", str(af2_env), "--python", "3.11"], log_path=logs / "venv_af2.log")
        af2_py = str(af2_env / "bin" / "python")
        run_cmd(
            [*uv, "pip", "install", "--python", af2_py, "jax[cuda12]", "git+https://github.com/sokrypton/ColabDesign.git"],
            log_path=logs / "install_af2.log",
        )

    return {
        "rfd4_dir": rfd4_dir,
        "rfd4_gen": rfd4_env / "bin" / "rfd4-generate",
        "rfd4_data": weights / "rfd4_data_path",
        "mpnn_dir": mpnn_dir,
        "mpnn_py": mpnn_env / "bin" / "python",
        "af2_py": af2_env / "bin" / "python",
        "af2_params": weights / "af2_params",
    }


def write_mpnn_input_pdb(
    cif_path: Path,
    out_pdb: Path,
    *,
    include_glycan_hetatm: bool,
    include_ca_hetatm: bool = False,
) -> tuple[int, list[int]]:
    """Convert RFD4 generated mmCIF into PDB preserving Chain B (1..L), Chain A, optional C..N sugars & O CA ion.

    Returns `(binder_len, fixed_ca2_motif_positions_1based)` (non-empty when `include_ca_hetatm=True`).
    """
    import colab_common as cc  # noqa: E402

    atoms = cc.parse_struct_heavy_atoms(cif_path)
    b_atoms = [a for a in atoms if a["chain"] == "B" and a.get("record", "ATOM") == "ATOM"]
    b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
    b_remap = {old: idx for idx, old in enumerate(b_res_old, start=1)}

    # Detect fixed Ca2+-coordinating residues on Chain B (< 3.2 A oxygen to Chain O CA ion)
    fixed_ca2_1based: list[int] = []
    if include_ca_hetatm:
        ca_atoms = [a for a in atoms if a["chain"] in CA_CHAINS or str(a["comp"]).upper() == "CA"]
        if ca_atoms:
            ca_xyz = np.asarray(ca_atoms[0]["xyz"], dtype=np.float64)
            hit_old: set[int] = set()
            for a in b_atoms:
                if str(a["el"]).upper() == "O" and str(a["comp"]).upper() in ("GLN", "ASP", "GLU", "ASN"):
                    if float(np.linalg.norm(np.asarray(a["xyz"], dtype=np.float64) - ca_xyz)) <= 3.2:
                        hit_old.add(int(a["resnum"]))
            fixed_ca2_1based = sorted(b_remap[r] for r in hit_old if r in b_remap)

    lines: list[str] = []
    serial = 1
    for cid in sorted({a["chain"] for a in atoms if a["chain"] != "B"}):
        is_gly = cid in A3G3F_CHAINS
        is_ca = cid in CA_CHAINS
        if is_gly and not include_glycan_hetatm:
            continue
        if is_ca and not include_ca_hetatm:
            continue
        c_atoms = [a for a in atoms if a["chain"] == cid]
        for a in c_atoms:
            rec = "HETATM" if (is_gly or is_ca) else "ATOM"
            lines.append(
                cc.format_pdb_line(
                    serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id=cid,
                    res_seq=int(a["resnum"]), xyz=a["xyz"], element=a["el"], record=rec,
                )
            )
            serial += 1
        lines.append(f"TER   {serial:5d}")
        serial += 1

    for old_r in b_res_old:
        for a in b_atoms:
            if int(a["resnum"]) != old_r:
                continue
            lines.append(
                cc.format_pdb_line(
                    serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id="B",
                    res_seq=b_remap[old_r], xyz=a["xyz"], element=a["el"], record="ATOM",
                )
            )
            serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(b_res_old), fixed_ca2_1based


def parse_mpnn_clean_seqs(fa_path: Path, binder_len: int) -> list[dict[str, Any]]:
    """Parse LigandMPNN/SolubleMPNN .fa output and return 0 Cys / 0 Pro / 0 sequon binder sequences sorted by conf."""
    if not fa_path.exists():
        return []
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

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h, seq_all in recs[1:]:
        parts = [p.strip().upper() for p in seq_all.split(":") if p.strip()]
        b_seq = next((p for p in parts if len(p) == int(binder_len)), parts[-1] if parts else "")
        if not b_seq or len(b_seq) != int(binder_len) or b_seq in seen or not is_hygiene_000(b_seq):
            continue
        seen.add(b_seq)
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        conf = float(m.group(1)) if m else 0.0
        out.append({"sequence": b_seq, "mpnn_conf": round(conf, 4)})
    out.sort(key=lambda x: -float(x["mpnn_conf"]))
    return out


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute exact Kabsch superposition RMSD between two (N, 3) point clouds (row-vector convention: Pc @ R.T - Qc)."""
    P_arr = np.asarray(P, dtype=np.float64)
    Q_arr = np.asarray(Q, dtype=np.float64)
    if len(P_arr) == 0 or len(P_arr) != len(Q_arr):
        return 99.0
    Pc = P_arr - P_arr.mean(axis=0)
    Qc = Q_arr - Q_arr.mean(axis=0)
    H = Pc.T @ Qc
    U, _S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1.0
        R = Vt.T @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def run_open_af2_apo_batch(
    af2_py: Path,
    af2_params: Path,
    items: list[dict[str, Any]],
    out_dir: Path,
    log_path: Path,
) -> dict[str, dict[str, Any]]:
    """Run open ColabDesign AF2 monomer (`model_1_ptm`) on designed binder sequences and compute apo_pLDDT & apo_ca_rmsd."""
    if not items:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_json = out_dir / "af2_jobs.json"
    res_json = out_dir / "af2_results.json"
    jobs_json.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    driver = r"""
import json, pathlib, sys, urllib.request, tarfile
import numpy as np
jobs_p, res_p, params_d, out_d = [pathlib.Path(x) for x in sys.argv[1:5]]
params_d.mkdir(parents=True, exist_ok=True)
if not (params_d / "params_model_1_ptm.npz").exists():
    tar_p = params_d / "alphafold_params_2022-12-06.tar"
    urllib.request.urlretrieve("https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar", str(tar_p))
    with tarfile.open(tar_p, "r") as tf:
        tf.extractall(params_d)
    tar_p.unlink(missing_ok=True)
from colabdesign import mk_afdesign_model
def ca_from_pdb(p):
    pts = []
    for ln in pathlib.Path(p).read_text().splitlines():
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            pts.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.asarray(pts, dtype=np.float64)
def ca_from_cif_chain_b(p):
    pts, cols, in_l = [], [], False
    for ln in pathlib.Path(p).read_text().splitlines():
        s = ln.strip()
        if s == "loop_":
            cols, in_l = [], True
            continue
        if in_l and s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            continue
        if in_l and cols and s.startswith("ATOM"):
            t = s.split()
            if len(t) < len(cols):
                continue
            d = dict(zip(cols, t))
            if d.get("auth_asym_id", d.get("label_asym_id")) == "B" and d.get("label_atom_id") == "CA":
                pts.append([float(d["Cartn_x"]), float(d["Cartn_y"]), float(d["Cartn_z"])])
        elif in_l and cols and not s.startswith(("ATOM", "HETATM")):
            in_l = False
    return np.asarray(pts, dtype=np.float64)
def kabsch_rmsd(P, Q):
    if len(P) == 0 or len(P) != len(Q):
        return 99.0
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))
m = mk_afdesign_model(protocol="hallucination", data_dir=str(params_d), use_templates=False)
jobs = sorted(json.loads(jobs_p.read_text()), key=lambda x: len(x["sequence"]))
cur_len = None
out = {}
for j in jobs:
    did, seq, bb_cif = j["design_id"], j["sequence"], j["bb_cif"]
    L = len(seq)
    if L != cur_len:
        m.prep_inputs(length=L)
        cur_len = L
    m.predict(seq=seq, models=[0], num_recycles=3, verbose=False)
    plddt = float(np.mean(m.aux["plddt"]) * 100.0)
    pdb_out = out_d / f"{did}_apo.pdb"
    m.save_pdb(str(pdb_out))
    rmsd = kabsch_rmsd(ca_from_pdb(pdb_out), ca_from_cif_chain_b(bb_cif))
    out[did] = {"apo_plddt": round(plddt, 2), "apo_ca_rmsd": round(rmsd, 3), "apo_pdb": str(pdb_out)}
res_p.write_text(json.dumps(out, indent=2) + "\n")
"""
    run_cmd([str(af2_py), "-c", driver, str(jobs_json), str(res_json), str(af2_params), str(out_dir)], log_path=log_path)
    return json.loads(res_json.read_text(encoding="utf-8"))


def write_target_chain_a_pdb(cif_path: Path, out_pdb: Path) -> int:
    """Extract clean Chain A protein heavy atoms (Sushi4-5 549..726) from CIF to PDB for AF2-Multimer M2 screen."""
    import colab_common as cc  # noqa: E402

    atoms = cc.parse_struct_heavy_atoms(cif_path)
    a_atoms = [a for a in atoms if a["chain"] == "A" and a.get("record", "ATOM") == "ATOM"]
    if not a_atoms:
        raise ValueError(f"No Chain A protein atoms in {cif_path}")
    a_res = sorted({int(a["resnum"]) for a in a_atoms})
    remap = {old: idx for idx, old in enumerate(a_res, start=1)}
    lines: list[str] = []
    serial = 1
    for old_r in a_res:
        for a in a_atoms:
            if int(a["resnum"]) != old_r:
                continue
            lines.append(
                cc.format_pdb_line(
                    serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id="A",
                    res_seq=remap[old_r], xyz=a["xyz"], element=a["el"], record="ATOM",
                )
            )
            serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(a_res)


def run_open_af2_homodimer_batch(
    af2_py: Path,
    af2_params: Path,
    items: list[dict[str, Any]],
    out_dir: Path,
    log_path: Path,
    *,
    hd_iptm_max: float = 0.25,
) -> dict[str, dict[str, Any]]:
    """Run hoisted ColabDesign AF2-Multimer v3 apo 2x homodimer pre-filter ([seq, seq], hd_iptm < 0.25)."""
    if not items:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_json = out_dir / "af2_hd_jobs.json"
    res_json = out_dir / "af2_hd_results.json"
    jobs_json.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    driver = r"""
import json, pathlib, sys
import numpy as np
jobs_p, res_p, params_d, out_d = [pathlib.Path(x) for x in sys.argv[1:5]]
hd_max = float(sys.argv[5])
from colabdesign import mk_afdesign_model
m = mk_afdesign_model(protocol="hallucination", use_multimer=True, data_dir=str(params_d), use_templates=False)
jobs = sorted(json.loads(jobs_p.read_text()), key=lambda x: len(x["sequence"]))
cur_len = None
out = {}
for j in jobs:
    did, seq = j["design_id"], j["sequence"]
    L = len(seq)
    if L != cur_len:
        m.prep_inputs(length=L, copies=2)
        cur_len = L
    m.predict(seq=seq, models=[0], num_recycles=3, verbose=False)
    log_d = m.aux.get("log", {})
    hd_iptm = float(log_d.get("i_ptm", m.aux.get("i_ptm", 0.0)))
    out[did] = {"hd_iptm": round(hd_iptm, 4), "hd_pass": bool(hd_iptm < hd_max)}
res_p.write_text(json.dumps(out, indent=2) + "\n")
"""
    run_cmd(
        [str(af2_py), "-c", driver, str(jobs_json), str(res_json), str(af2_params), str(out_dir), str(hd_iptm_max)],
        log_path=log_path,
    )
    return json.loads(res_json.read_text(encoding="utf-8"))


def run_open_af2_multimer_m2_batch(
    af2_py: Path,
    af2_params: Path,
    target_pdb: Path,
    target_len: int,
    items: list[dict[str, Any]],
    out_dir: Path,
    log_path: Path,
    *,
    m2_iptm_min: float = 0.70,
    m2_pae_max: float = 6.0,
) -> dict[str, dict[str, Any]]:
    """Run hoisted AF2-Multimer v3 complex pre-screen for Track C1-DI M2 + Sushi4-5 (m2_iptm >= 0.70, pae <= 6.0 A)."""
    if not items:
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_json = out_dir / "af2_m2_jobs.json"
    res_json = out_dir / "af2_m2_results.json"
    jobs_json.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")

    driver = r"""
import json, pathlib, sys
import numpy as np
jobs_p, res_p, params_d, target_pdb, out_d = [pathlib.Path(x) for x in sys.argv[1:6]]
target_len, iptm_min, pae_max = int(sys.argv[6]), float(sys.argv[7]), float(sys.argv[8])
from colabdesign import mk_afdesign_model
m = mk_afdesign_model(protocol="binder", use_multimer=True, data_dir=str(params_d), use_templates=False)
jobs = sorted(json.loads(jobs_p.read_text()), key=lambda x: len(x["sequence"]))
cur_len = None
out = {}
for j in jobs:
    did, seq = j["design_id"], j["sequence"]
    L = len(seq)
    if L != cur_len:
        m.prep_inputs(pdb_filename=str(target_pdb), chain="A", binder_len=L, use_binder_template=False)
        cur_len = L
    m.predict(seq=seq, models=[0], num_recycles=3, verbose=False)
    log_d = m.aux.get("log", {})
    m2_iptm = float(log_d.get("i_ptm", m.aux.get("i_ptm", 0.0)))
    pae_mat = m.aux.get("pae")
    if pae_mat is not None and len(pae_mat) >= target_len + L:
        pae_arr = np.asarray(pae_mat, dtype=np.float64)
        m2_pae = float(0.5 * (pae_arr[:target_len, target_len:target_len + L].mean() + pae_arr[target_len:target_len + L, :target_len].mean()))
    else:
        m2_pae = float(log_d.get("i_pae", 1.0)) * 31.0
    pdb_out = out_d / f"{did}_m2_multimer.pdb"
    m.save_pdb(str(pdb_out))
    out[did] = {
        "m2_iptm": round(m2_iptm, 4),
        "m2_pae": round(m2_pae, 2),
        "m2_multimer_pass": bool(m2_iptm >= iptm_min and m2_pae <= pae_max),
        "m2_multimer_pdb": str(pdb_out),
    }
res_p.write_text(json.dumps(out, indent=2) + "\n")
"""
    run_cmd(
        [
            str(af2_py), "-c", driver,
            str(jobs_json), str(res_json), str(af2_params), str(target_pdb), str(out_dir),
            str(target_len), str(m2_iptm_min), str(m2_pae_max),
        ],
        log_path=log_path,
    )
    return json.loads(res_json.read_text(encoding="utf-8"))


def select_rfd4_batch_ladder(vram_gb: float) -> tuple[int, ...]:
    """Return VRAM-scaled RFD4 batch_size OOM backoff ladder: >=36GB -> (8,4,2,1), >=20GB -> (4,2,1), else (2,1)."""
    v = float(vram_gb)
    if v >= 36.0:
        return (8, 4, 2, 1)
    if v >= 20.0:
        return (4, 2, 1)
    return (2, 1)


def detect_gpu_vram_gb() -> float:
    """Detect total GPU VRAM in GiB via torch.cuda (with nvidia-smi fallback; returns 0.0 if unavailable)."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return float(torch.cuda.get_device_properties(0).total_memory) / float(1024 ** 3)
    except Exception:
        pass
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, capture_output=True, timeout=10.0,
        )
        if p.returncode == 0 and p.stdout.strip():
            mib = float(p.stdout.strip().splitlines()[0].strip())
            return mib / 1024.0
    except Exception:
        pass
    return 0.0


def run_track(
    *,
    track: str,
    target_cif: Path,
    n_designs: int,
    n_mpnn: int,
    seed: int,
    paths: dict[str, Path],
    work_dir: Path,
    out_dir: Path,
    ca2_arm: str = "M",
) -> list[dict[str, Any]]:
    """Run one Colab Stage C1 track (`di`, `composite`, or `ca2`): RFD4 -> MPNN -> AF2 apo -> AF2 homodimer (+ AF2-Multimer for DI)."""
    tag = f"{track}_{ca2_arm}" if track == "ca2" else track
    tdir = work_dir / f"track_{tag}"
    tdir.mkdir(parents=True, exist_ok=True)
    spec_yaml = tdir / f"spec_{tag}.yaml"
    spec_yaml.write_text(f"optc_{tag}:\n  input: {target_cif}\n  input_as_annotated_cif: true\n", encoding="utf-8")

    gen_dir = tdir / "gen_rfd4"
    gen_dir.mkdir(parents=True, exist_ok=True)
    vram_gb = detect_gpu_vram_gb()
    bs_ladder = select_rfd4_batch_ladder(vram_gb)
    for idx_bs, bs in enumerate(bs_ladder):
        try:
            cmd = build_rfd4_cmd(
                rfd4_gen=paths["rfd4_gen"],
                spec_yaml=spec_yaml,
                num_replicates=n_designs,
                batch_size=bs,
                seed=seed,
                run_name=f"w11_optc_{tag}",
                out_dir=gen_dir,
            )
            log(f"[{tag}] RFD4-Proteina: n={n_designs}, bs={bs} (vram={vram_gb:.1f}GB, ladder={bs_ladder}), seed={seed}")
            run_cmd(
                cmd,
                cwd=paths["rfd4_dir"],
                env={"DATA_PATH": str(paths["rfd4_data"]), "WANDB_MODE": "disabled"},
                log_path=tdir / f"rfd4_{tag}_bs{bs}.log",
            )
            break
        except RuntimeError as exc:
            if bs == bs_ladder[-1] or "memory" not in str(exc).lower():
                raise
            nxt = bs_ladder[idx_bs + 1]
            log(f"[{tag}] RFD4 OOM at bs={bs}; backing off to bs={nxt}")

    cifs = sorted((gen_dir / "inference_samples").rglob("*_generated.cif")) if (gen_dir / "inference_samples").exists() else []
    log(f"[{tag}] Collected {len(cifs)} RFD4 backbones; running {'SolubleMPNN' if track == 'di' else 'LigandMPNN (atom context)'}...")

    bb_out_dir = out_dir / f"backbones_{tag}"
    bb_out_dir.mkdir(parents=True, exist_ok=True)
    design_rows: list[dict[str, Any]] = []
    include_gly = track in ("composite", "ca2")
    include_ca = track == "ca2"

    for idx, cif_p in enumerate(cifs, start=1):
        bb_id = f"optc_{tag}_{idx:03d}"
        saved_cif = bb_out_dir / f"{bb_id}.cif"
        shutil.copy2(cif_p, saved_cif)
        mpnn_pdb = tdir / "mpnn_in" / f"{bb_id}.pdb"
        b_len, fixed_pos = write_mpnn_input_pdb(
            saved_cif, mpnn_pdb, include_glycan_hetatm=include_gly, include_ca_hetatm=include_ca
        )
        mpnn_out = tdir / "mpnn_out" / bb_id
        mpnn_cmd = build_mpnn_cmd(
            track,
            mpnn_py=paths["mpnn_py"],
            pdb_path=mpnn_pdb,
            out_folder=mpnn_out,
            binder_len=b_len,
            seed=seed + idx,
            n_samples=n_mpnn,
            fixed_positions_1based=fixed_pos,
        )
        run_cmd(mpnn_cmd, cwd=paths["mpnn_dir"], env={"OMP_NUM_THREADS": "4"}, log_path=tdir / f"mpnn_{bb_id}.log")
        seqs = parse_mpnn_clean_seqs(mpnn_out / "seqs" / f"{bb_id}.fa", binder_len=b_len)
        if track == "ca2":
            seqs = [s for s in seqs if not has_poly_de_outside_site(s["sequence"], fixed_pos)]
        for s_idx, srec in enumerate(seqs[:2], start=1):
            row: dict[str, Any] = {
                "design_id": f"{bb_id}_m{s_idx:02d}",
                "track": track,
                "mpnn_model": "soluble_mpnn" if track == "di" else "ligand_mpnn_atom_context",
                "fixed_ca2_positions_1based": fixed_pos,
                "bb_cif": str(saved_cif),
                "bb_cif_rel": f"backbones_{tag}/{bb_id}.cif",
                "binder_len": b_len,
                "sequence": srec["sequence"],
                "mpnn_conf": srec["mpnn_conf"],
            }
            if track == "ca2":
                row["ca2_arm"] = ca2_arm
            design_rows.append(row)

    # 1) Open AF2 monomer apo verification (pLDDT >= 88, RMSD <= 1.2 A)
    af2_out = out_dir / f"apo_{tag}"
    af2_map = run_open_af2_apo_batch(
        paths["af2_py"], paths["af2_params"], design_rows, af2_out, log_path=tdir / f"af2_apo_{tag}.log"
    )
    for r in design_rows:
        r.update(af2_map.get(r["design_id"], {"apo_plddt": 0.0, "apo_ca_rmsd": 99.0}))

    # 2) Open AF2 apo 2x homodimer pre-filter (hd_iptm < 0.25) on passing apo hits across ALL tracks
    apo_pass_rows = [
        r for r in design_rows
        if float(r.get("apo_plddt", 0.0)) >= 88.0 and float(r.get("apo_ca_rmsd", 99.0)) <= 1.2
    ]
    log(f"[{tag}] AF2 apo pass: {len(apo_pass_rows)}/{len(design_rows)}; running AF2 2x homodimer pre-filter (hd_iptm < 0.25)...")
    if apo_pass_rows:
        hd_map = run_open_af2_homodimer_batch(
            paths["af2_py"], paths["af2_params"], apo_pass_rows, out_dir / f"homodimer_{tag}",
            log_path=tdir / f"af2_hd_{tag}.log", hd_iptm_max=0.25,
        )
        for r in apo_pass_rows:
            r.update(hd_map.get(r["design_id"], {"hd_iptm": 1.0, "hd_pass": False}))

    # 3) Track C1-DI M2 protein-only AF2-Multimer complex pre-screen (m2_iptm >= 0.70, m2_pae <= 6.0 A)
    if track == "di" and apo_pass_rows:
        hd_pass_rows = [r for r in apo_pass_rows if r.get("hd_pass")]
        log(f"[{tag}] AF2 homodimer pass: {len(hd_pass_rows)}/{len(apo_pass_rows)}; running AF2-Multimer M2+Sushi4-5 pre-screen...")
        if hd_pass_rows:
            t_pdb = tdir / "target_s4s5_chainA.pdb"
            t_len = write_target_chain_a_pdb(target_cif, t_pdb)
            m2_map = run_open_af2_multimer_m2_batch(
                paths["af2_py"], paths["af2_params"], t_pdb, t_len, hd_pass_rows, out_dir / f"m2_multimer_{tag}",
                log_path=tdir / f"af2_m2_{tag}.log", m2_iptm_min=0.70, m2_pae_max=6.0,
            )
            for r in hd_pass_rows:
                r.update(m2_map.get(r["design_id"], {"m2_iptm": 0.0, "m2_pae": 31.0, "m2_multimer_pass": False}))
    return design_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Option C 3-Track Colab Worker (DI + Composite + Ca2+ Motif).")
    ap.add_argument("--track", choices=("di", "composite", "ca2", "both", "all"), default="both")
    ap.add_argument("--di-cif", type=Path, required=True)
    ap.add_argument("--comp-cif", type=Path, required=True)
    ap.add_argument("--ca2-cif", type=Path, default=None)
    ap.add_argument("--ca2-arm-l-cif", type=Path, default=None)
    ap.add_argument("--ca2-arm", choices=("M", "L", "N", "all"), default="M")
    ap.add_argument("--full-bare-cif", type=Path, required=True)
    ap.add_argument("--n-di", type=int, default=48)
    ap.add_argument("--n-comp", type=int, default=64)
    ap.add_argument("--n-ca2", type=int, default=48)
    ap.add_argument("--n-mpnn", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    work_dir = Path("/content/optC_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = setup_environments(work_dir)
    paths["rfd4_data"].mkdir(parents=True, exist_ok=True)

    all_designs: list[dict[str, Any]] = []
    if args.track in ("di", "both", "all"):
        all_designs.extend(
            run_track(
                track="di", target_cif=args.di_cif, n_designs=args.n_di, n_mpnn=args.n_mpnn,
                seed=args.seed, paths=paths, work_dir=work_dir, out_dir=args.out_dir,
            )
        )
    if args.track in ("composite", "both", "all"):
        all_designs.extend(
            run_track(
                track="composite", target_cif=args.comp_cif, n_designs=args.n_comp, n_mpnn=args.n_mpnn,
                seed=args.seed + 10000, paths=paths, work_dir=work_dir, out_dir=args.out_dir,
            )
        )
    if args.track in ("ca2", "all"):
        arm_jobs: list[tuple[str, Path, int]] = []
        if args.ca2_arm in ("M", "all"):
            if args.ca2_cif is None or not args.ca2_cif.exists():
                raise FileNotFoundError(f"Track ca2 arm M requested but --ca2-cif missing: {args.ca2_cif}")
            arm_jobs.append(("M", args.ca2_cif, args.seed + 20000))
        if args.ca2_arm in ("L", "all"):
            arm_l_p = args.ca2_arm_l_cif
            if arm_l_p is None and args.ca2_cif is not None:
                cand = args.ca2_cif.parent / "optionC_ca2_armL_s4s5_549_726_a3g3f.cif"
                if cand.exists():
                    arm_l_p = cand
            if arm_l_p is None or not arm_l_p.exists():
                raise FileNotFoundError(f"Track ca2 arm L requested but arm L CIF missing: {arm_l_p}")
            arm_jobs.append(("L", arm_l_p, args.seed + 30000))
        if args.ca2_arm == "N":
            raise ValueError("Arm N failed steric audit (9 protein clashes < 2.5 A); use --ca2-arm M, L, or all.")
        n_per_arm = max(1, args.n_ca2 // len(arm_jobs)) if args.ca2_arm == "all" else args.n_ca2
        for arm_id, arm_cif, arm_seed in arm_jobs:
            all_designs.extend(
                run_track(
                    track="ca2", target_cif=arm_cif, n_designs=n_per_arm, n_mpnn=args.n_mpnn,
                    seed=arm_seed, paths=paths, work_dir=work_dir, out_dir=args.out_dir, ca2_arm=arm_id,
                )
            )

    payload = {
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "track": args.track,
        "ca2_arm": args.ca2_arm,
        "n_di_requested": args.n_di,
        "n_comp_requested": args.n_comp,
        "n_ca2_requested": args.n_ca2 if args.track in ("ca2", "all") else 0,
        "n_designs_emitted": len(all_designs),
        "designs": all_designs,
    }
    (args.out_dir / "optionC_worker_designs.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log(f"DONE: emitted {len(all_designs)} designs to {args.out_dir / 'optionC_worker_designs.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
