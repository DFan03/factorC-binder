#!/usr/bin/env python3
"""Self-contained Google Colab remote GPU worker for Wave 10 Module 1 (RFD4 + Proteina-Complexa + LigandMPNN + A3G3F Graft)."""
from __future__ import annotations

import json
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

# Allow running both via `colab exec -f` on `/content` and local pytest imports
SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content")
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] [colab-m1] {msg}", flush=True)


def run_cmd(
    cmd: list[str] | str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    log_path: Path | None = None,
    shell: bool = False,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env["MPLBACKEND"] = "Agg"
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        shell=shell,
        text=True,
        capture_output=True,
    )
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
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    return (parts[0], int(float(parts[1])))


def setup_environments(work_dir: Path) -> dict[str, Path]:
    """Install uv, RFD4-Proteina v0.0.3, Proteina-Complexa, and LigandMPNN cleanly on Colab."""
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

    # 2. Proteina-Complexa
    cpx_dir = tools / "Proteina-Complexa"
    cpx_env = envs / "complexa"
    cpx_ckpt = weights / "proteina_complexa"
    cpx_ckpt.mkdir(parents=True, exist_ok=True)
    if not cpx_dir.exists():
        log("Cloning Proteina-Complexa...")
        run_cmd(
            ["git", "clone", "--depth", "1", "https://github.com/NVIDIA-Digital-Bio/Proteina-Complexa.git", str(cpx_dir)],
            log_path=logs / "clone_complexa.log",
        )
    cpx_py = str(cpx_env / "bin" / "python")
    if not (cpx_env / "bin" / "python").exists():
        log("Creating /content/envs/complexa (Python 3.12)...")
        run_cmd([*uv_cmd, "venv", str(cpx_env), "--python", "3.12"], log_path=logs / "venv_cpx.log")
        run_cmd(
            [*uv_cmd, "pip", "install", "--python", cpx_py, "torch==2.7.0", "--index-url", "https://download.pytorch.org/whl/cu126"],
            log_path=logs / "install_cpx_torch.log",
        )
        run_cmd(
            [
                *uv_cmd, "pip", "install", "--python", cpx_py,
                "--extra-index-url", "https://download.pytorch.org/whl/cu126",
                "--index-strategy", "unsafe-best-match",
                "-c", "env/constraints.txt",
                "python-dotenv>=1.2.2,<2", "einops>=0.7,<1", "dm-tree==0.1.8", "loguru==0.7.2",
                "numpy>=1.23.5,<2", "tqdm==4.66.4", "joblib==1.4.2", "rich==14.0.0",
                "omegaconf", "pydantic", "rich-click", "multipledispatch", "wget==3.2",
                "lightning>=2.5.0,<2.6", "hydra-core==1.3.1", "ml-collections==0.1.1",
                "jaxtyping", "loralib", "transformers>=5.3.0", "pandas>=2.3.0",
                "scipy>=1.13.1,<2", "h5py", "xarray", "deepdiff>=8.6.1", "plotly",
                "seaborn", "scikit-learn", "atomworks[ml,openbabel]==3.0.4",
                "biopandas==0.5.1", "biopython", "biotite==1.6.0", "cpdb-protein==0.2.0",
                "mdtraj==1.10.2", "wandb==0.23.1", "hatchling", "editables", "huggingface_hub",
            ],
            cwd=cpx_dir,
            log_path=logs / "install_cpx_deps.log",
        )
        run_cmd([*uv_cmd, "pip", "install", "--python", cpx_py, "--no-deps", "--no-build-isolation", "-e", "."], cwd=cpx_dir, log_path=logs / "install_cpx_ed.log")
        run_cmd([*uv_cmd, "pip", "install", "--python", cpx_py, "--no-deps", "graphein==1.7.7"], log_path=logs / "install_cpx_graphein.log")
        try:
            run_cmd(
                [*uv_cmd, "pip", "install", "--python", cpx_py, "torch_scatter", "--only-binary=:all:", "-f", "https://data.pyg.org/whl/torch-2.7.0+cu126.html"],
                log_path=logs / "install_cpx_scatter.log",
            )
        except RuntimeError:
            run_cmd([*uv_cmd, "pip", "install", "--python", cpx_py, "--no-build-isolation", "torch_scatter==2.1.2"], log_path=logs / "install_cpx_scatter_src.log")

    if not (cpx_ckpt / "complexa_ligand.ckpt").exists() or not (cpx_ckpt / "complexa_ligand_ae.ckpt").exists():
        log("Downloading Proteina-Complexa ligand weights from HF...")
        dl_code = (
            "from huggingface_hub import hf_hub_download\n"
            f"for f in ('complexa_ligand.ckpt', 'complexa_ligand_ae.ckpt'):\n"
            f"    hf_hub_download('nvidia/NV-Proteina-Complexa-Ligand-Target-160M-v1', filename=f, local_dir={str(cpx_ckpt)!r})\n"
        )
        run_cmd([cpx_py, "-c", dl_code], log_path=logs / "dl_cpx_weights.log")

    # 3. LigandMPNN
    mpnn_dir = tools / "LigandMPNN"
    mpnn_env = envs / "mpnn"
    if not mpnn_dir.exists():
        log("Cloning LigandMPNN + downloading model params...")
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/dauparas/LigandMPNN.git", str(mpnn_dir)], log_path=logs / "clone_mpnn.log")
        run_cmd(["bash", "get_model_params.sh", "./model_params"], cwd=mpnn_dir, log_path=logs / "dl_mpnn_params.log")
        # Patch numpy 1.26 compatibility if needed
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
        "cpx_dir": cpx_dir,
        "cpx_py": cpx_env / "bin" / "python",
        "cpx_ckpt": cpx_ckpt,
        "mpnn_dir": mpnn_dir,
        "mpnn_py": mpnn_env / "bin" / "python",
    }


def _run_ligand_mpnn(
    *,
    mpnn_py: Path,
    mpnn_dir: Path,
    pdb_path: Path,
    out_dir: Path,
    binder_len: int,
    seed: int,
    bias_aa: str = "C:-100,P:-100",
    n_samples: int = 8,
) -> list[dict[str, Any]]:
    fa = out_dir / "seqs" / f"{pdb_path.stem}.fa"
    if not fa.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        red = " ".join(f"B{i}" for i in range(1, binder_len + 1))
        cmd = [
            str(mpnn_py), "run.py",
            "--model_type", "ligand_mpnn",
            "--checkpoint_ligand_mpnn", "./model_params/ligandmpnn_v_32_010_25.pt",
            "--seed", str(seed),
            "--pdb_path", str(pdb_path),
            "--out_folder", str(out_dir),
            "--redesigned_residues", red,
            "--omit_AA", "CP",
            "--bias_AA", bias_aa,
            "--number_of_batches", str(max(1, n_samples // 4)),
            "--batch_size", "4",
            "--temperature", "0.15",
            "--ligand_mpnn_use_atom_context", "1",
        ]
        sc_ckpt = mpnn_dir / "model_params" / "ligandmpnn_sc_v_32_002_16.pt"
        if sc_ckpt.exists():
            cmd.extend(["--pack_side_chains", "1", "--checkpoint_path_sc", str(sc_ckpt), "--number_of_packs_per_design", "1"])
        run_cmd(cmd, cwd=mpnn_dir, env={"OMP_NUM_THREADS": "4"})

    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in fa.read_text(encoding="utf-8").splitlines():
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

    out: list[dict[str, Any]] = []
    for idx, (h, seq_all) in enumerate(recs[1:], 1):
        m = re.search(r"overall_confidence=([-+]?\d*\.?\d+)", h)
        conf = float(m.group(1)) if m else 0.0
        parts = seq_all.split(":")
        b_seq = parts[1] if len(parts) >= 2 else parts[-1]
        m_id = re.search(r"id=(\d+)", h)
        sid = int(m_id.group(1)) if m_id else idx
        cand_packed = out_dir / "packed" / f"{pdb_path.stem}_packed_{sid}_1.pdb"
        cand_bb = out_dir / "backbones" / f"{pdb_path.stem}_{sid}.pdb"
        packed_p = cand_packed if cand_packed.exists() else (cand_bb if cand_bb.exists() else pdb_path)
        out.append({"conf": conf, "sequence": b_seq, "struct_pdb": str(packed_p)})
    out.sort(key=lambda x: -float(x["conf"]))
    return out


def _write_clean_mpnn_pdb(cc: Any, src_path: Path, out_pdb: Path, *, is_complexa: bool) -> tuple[str, int]:
    atoms = cc.parse_struct_heavy_atoms(src_path)
    b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
    s_atoms = [a for a in atoms if str(a["chain"]) != "B"]
    if not b_atoms or not s_atoms:
        raise ValueError(f"Missing binder or sugar atoms in {src_path}")
    b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
    b_remap = {old: idx for idx, old in enumerate(b_res_old, 1)}
    self_seq = cc.extract_chain_seq(b_atoms, "B")

    lines: list[str] = []
    serial = 1
    for a in b_atoms:
        lines.append(
            cc.format_pdb_line(
                serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id="B",
                res_seq=b_remap[int(a["resnum"])], xyz=a["xyz"], element=a["el"], record="ATOM",
            )
        )
        serial += 1
    for a in s_atoms:
        ch = "A" if is_complexa else str(a["chain"])
        lines.append(
            cc.format_pdb_line(
                serial=serial, atom_name=a["atom"], res_name=a["comp"], chain_id=ch,
                res_seq=int(a["resnum"]), xyz=a["xyz"], element=a["el"], record="HETATM",
            )
        )
        serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return self_seq, len(b_res_old)


def main() -> int:
    t_start = time.time()
    input_tar = Path(os.environ.get("W10_INPUT_TAR", "/content/m1_inputs.tar.gz"))
    out_tar = Path(os.environ.get("W10_OUT_TAR", "/content/m1_dry_out.tar.gz"))
    seed_base = int(os.environ.get("W10_SEED", "1000"))
    n_rfd4_1a = int(os.environ.get("W10_N_RFD4_OPT1A", "8"))
    n_rfd4_1b = int(os.environ.get("W10_N_RFD4_OPT1B", "17"))
    n_cpx_1a = int(os.environ.get("W10_N_CPX_OPT1A", "7"))
    n_cpx_1b = int(os.environ.get("W10_N_CPX_OPT1B", "17"))
    cpx_nsteps = int(os.environ.get("W10_CPX_NSTEPS", "400"))
    shard_tag = os.environ.get("W10_SHARD_TAG", "").strip()
    id_prefix = f"{shard_tag}_" if shard_tag else ""

    work_dir = Path("/content/work_m1")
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
    prep_dir = inputs_dir / "m1_prep"
    arm2_cif = inputs_dir / "arm2_a3g3f_model.cif"
    logs_dir = work_dir / "logs"

    # Write local Colab-path RFD4 spec YAMLs
    rfd4_specs: dict[str, Path] = {}
    for opt in ("opt1a", "opt1b"):
        sp = work_dir / f"{opt}_rfd4_spec.yaml"
        sp.write_text(f"m1_{opt}:\n  input: {prep_dir / f'{opt}_rfd4.cif'}\n  input_as_annotated_cif: true\n", encoding="utf-8")
        rfd4_specs[opt] = sp

    rfd4_bs = 5 if vram_mib >= 20000 else 2
    cpx_bs = 4 if vram_mib >= 20000 else 2

    # 1. RFD4 Generation
    t_gen0 = time.time()
    for opt, n_rep, off in (("opt1a", n_rfd4_1a, 1), ("opt1b", n_rfd4_1b, 2)):
        if n_rep <= 0:
            continue
        out_d = work_dir / f"gen_arm1a_{opt}"
        out_d.mkdir(parents=True, exist_ok=True)
        log(f"Running RFD4 M1 {opt}: num_replicates={n_rep}, batch_size={rfd4_bs}, seed={seed_base + off}")
        run_cmd(
            [
                str(paths["rfd4_gen"]),
                f"inputs={rfd4_specs[opt]}",
                f"num_replicates={n_rep}",
                f"batch_size={min(rfd4_bs, n_rep)}",
                f"seed={seed_base + off}",
                f"run_name_=w10_colab_m1_{opt}",
                f"out_dir={out_d}",
                "recycle_strategy=thinking_medium",
                "compile_lengths=null",
                "~metrics",
            ],
            cwd=paths["rfd4_dir"],
            env={"DATA_PATH": str(paths["rfd4_data"]), "WANDB_MODE": "disabled"},
            log_path=logs_dir / f"rfd4_{opt}.log",
        )

    # 2. Proteina-Complexa Generation
    for opt, n_rep, off in (("opt1a", n_cpx_1a, 101), ("opt1b", n_cpx_1b, 102)):
        if n_rep <= 0:
            continue
        out_d = work_dir / f"gen_arm1b_{opt}"
        out_d.mkdir(parents=True, exist_ok=True)
        log(f"Running Proteina-Complexa M1 {opt}: nsamples={n_rep}, nsteps={cpx_nsteps}, batch_size={cpx_bs}, seed={seed_base + off}")
        run_env = {
            "DATA_PATH": str(paths["cpx_dir"] / "assets"),
            "RF3_CKPT_PATH": "/dev/null",
            "RF3_EXEC_PATH": "/dev/null",
            "WANDB_MODE": "disabled",
        }
        cmd = [
            str(paths["cpx_py"]), "-m", "proteinfoundation.generate",
            "--config-path", str(paths["cpx_dir"] / "configs"),
            "--config-name", "search_ligand_binder_local_pipeline",
            "hydra.job.chdir=false",
            f"hydra.run.dir={logs_dir / f'hydra_cpx_{opt}'}",
            f"++root_path={out_d}",
            f"++run_name=w10_colab_cpx_{opt}",
            f"++ckpt_path={paths['cpx_ckpt']}",
            f"++autoencoder_ckpt_path={paths['cpx_ckpt'] / 'complexa_ligand_ae.ckpt'}",
            f"++seed={seed_base + off}",
            "++gen_njobs=1",
            "++generation.search.algorithm=single-pass",
            "++generation.reward_model=null",
            f"++generation.args.nsteps={cpx_nsteps}",
            "++generation.filter.delete_non_top_n_samples=false",
            f"++generation.dataloader.batch_size={min(cpx_bs, n_rep)}",
            "++generation.dataloader.dataset.nres.low=45",
            "++generation.dataloader.dataset.nres.high=85",
            f"++generation.dataloader.dataset.nres.nsamples={n_rep}",
            "++generation.dataloader.dataset.nrepeat_per_sample=1",
            f"++generation.dataloader.dataset.conditional_features.0.pdb_path={prep_dir / f'{opt}_complexa.pdb'}",
            "++generation.dataloader.dataset.conditional_features.0.ligand=UNK",
            "++generation.dataloader.dataset.conditional_features.0.ligand_only=true",
            "++generation.dataloader.dataset.conditional_features.0.SMILES=null",
            "++generation.dataloader.dataset.conditional_features.0.use_bonds_from_file=true",
        ]
        run_cmd(cmd, cwd=paths["cpx_dir"], env=run_env, log_path=logs_dir / f"complexa_{opt}.log")
    gen_sec = time.time() - t_gen0

    # 3. Collect backbones
    bb_rows: list[dict[str, Any]] = []
    mpnn_in_dir = work_dir / "mpnn_in"
    for opt, arm, out_d, is_rfd4, seed_off in (
        ("opt1a", "arm1a_rfd4", work_dir / "gen_arm1a_opt1a", True, 1),
        ("opt1b", "arm1a_rfd4", work_dir / "gen_arm1a_opt1b", True, 2),
        ("opt1a", "arm1b_complexa", work_dir / "gen_arm1b_opt1a", False, 101),
        ("opt1b", "arm1b_complexa", work_dir / "gen_arm1b_opt1b", False, 102),
    ):
        if is_rfd4:
            files = sorted((out_d / "inference_samples").rglob("*_generated.cif")) if (out_d / "inference_samples").exists() else []
        else:
            files = sorted(p for p in out_d.glob("job_*/*.pdb") if not p.name.endswith("_binder.pdb"))
        for idx, fp in enumerate(files, 1):
            bb_id = f"{id_prefix}m1_{arm.split('_')[0]}_{opt}_{idx:03d}"
            mpnn_pdb = mpnn_in_dir / f"{bb_id}.pdb"
            self_seq, b_len = _write_clean_mpnn_pdb(cc, fp, mpnn_pdb, is_complexa=not is_rfd4)
            hyg = cc.count_seq_hygiene(self_seq)
            bb_rows.append(
                {
                    **cc.make_lineage_fields(
                        module_role="M1",
                        parent_backbone_id=bb_id,
                        sequence_track="rfd4_raw" if is_rfd4 else "complexa_self",
                        oracle_seed=seed_base + seed_off,
                        seq=self_seq,
                    ),
                    "target_option": opt,
                    "gen_arm": arm,
                    "binder_len": b_len,
                    "self_sequence": self_seq,
                    "self_hygiene_000_ok": hyg["hygiene_000_ok"],
                    "raw_struct": str(fp),
                    "mpnn_in_pdb": str(mpnn_pdb),
                }
            )
    cc.write_lineage_tsv(work_dir / "m1_backbones.tsv", bb_rows)
    log(f"Indexed {len(bb_rows)} M1 backbones")

    # 4. LigandMPNN + Complexa self hygiene
    mpnn_rows: list[dict[str, Any]] = []
    for bb_i, r in enumerate(bb_rows, 1):
        if bb_i % 25 == 0 or bb_i == len(bb_rows):
            log(f"LigandMPNN progress: {bb_i}/{len(bb_rows)}")
        bb_id = str(r["parent_backbone_id"])
        opt = str(r["target_option"])
        arm = str(r["gen_arm"])
        b_len = int(r["binder_len"])
        mpnn_pdb = Path(r["mpnn_in_pdb"])
        self_seq = str(r["self_sequence"])
        self_hyg = cc.count_seq_hygiene(self_seq)

        if arm == "arm1b_complexa":
            mpnn_rows.append(
                {
                    **cc.make_lineage_fields(
                        module_role="M1", parent_backbone_id=bb_id, sequence_track="complexa_self",
                        oracle_seed=r["oracle_seed"], seq=self_seq,
                    ),
                    "design_id": f"{bb_id}_self",
                    "target_option": opt,
                    "gen_arm": arm,
                    "binder_len": b_len,
                    "sequence": self_seq,
                    "mpnn_conf": "",
                    "hygiene_000_ok": self_hyg["hygiene_000_ok"],
                    "ala_frac": self_hyg["ala_frac"],
                    "struct_pdb": str(mpnn_pdb),
                    "kept_for_graft": int(self_hyg["hygiene_000_ok"] == 1),
                }
            )

        s_seed = zlib.crc32(bb_id.encode()) % 100000
        cands = _run_ligand_mpnn(
            mpnn_py=paths["mpnn_py"], mpnn_dir=paths["mpnn_dir"], pdb_path=mpnn_pdb,
            out_dir=work_dir / "mpnn_out" / bb_id, binder_len=b_len, seed=s_seed,
        )
        kept = 0
        seen: set[str] = set()
        for bias_try, cand_list in (("C:-100,P:-100", cands), ("C:-100,P:-100,N:-2.5", [])):
            if bias_try != "C:-100,P:-100" and kept < 2:
                cand_list = _run_ligand_mpnn(
                    mpnn_py=paths["mpnn_py"], mpnn_dir=paths["mpnn_dir"], pdb_path=mpnn_pdb,
                    out_dir=work_dir / "mpnn_out" / f"{bb_id}_resc", binder_len=b_len,
                    seed=s_seed + 1, bias_aa=bias_try,
                )
            for c in cand_list:
                seq = str(c["sequence"]).strip().upper()
                if len(seq) != b_len or seq in seen:
                    continue
                hyg = cc.count_seq_hygiene(seq)
                if hyg["hygiene_000_ok"] != 1:
                    continue
                seen.add(seq)
                kept += 1
                mpnn_rows.append(
                    {
                        **cc.make_lineage_fields(
                            module_role="M1", parent_backbone_id=bb_id, sequence_track="ligand_mpnn",
                            oracle_seed=s_seed, seq=seq,
                        ),
                        "design_id": f"{bb_id}_lmpnn{kept}",
                        "target_option": opt,
                        "gen_arm": arm,
                        "binder_len": b_len,
                        "sequence": seq,
                        "mpnn_conf": round(float(c["conf"]), 4),
                        "hygiene_000_ok": 1,
                        "ala_frac": hyg["ala_frac"],
                        "struct_pdb": str(c["struct_pdb"]),
                        "kept_for_graft": 1,
                    }
                )
                if kept >= 2:
                    break
    cc.write_lineage_tsv(work_dir / "m1_mpnn.tsv", mpnn_rows)

    # 5. Exit-vector + A3G3F 0-clash graft
    ref_atoms = cc.parse_struct_heavy_atoms(arm2_cif)
    graft_rows: list[dict[str, Any]] = []
    passing_pdbs_dir = work_dir / "passing_pdbs"
    passing_pdbs_dir.mkdir(parents=True, exist_ok=True)

    for r in mpnn_rows:
        if int(r["kept_for_graft"]) != 1 or int(r["hygiene_000_ok"]) != 1:
            continue
        opt = str(r["target_option"])
        sp = Path(r["struct_pdb"])
        if not sp.exists():
            continue
        atoms = cc.parse_struct_heavy_atoms(sp)
        b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
        s_atoms = [a for a in atoms if str(a["chain"]) != "B"]
        ev = cc.compute_m1_exit_vector_and_burial(
            b_atoms, s_atoms,
            reducing_chain=cc.OPT1A_CHAINS[0] if opt == "opt1a" else cc.OPT1B_CHAINS[0],
            distal_chains=cc.OPT1A_DISTAL_CHAINS if opt == "opt1a" else cc.OPT1B_DISTAL_CHAINS,
        )
        gr = cc.graft_m1_onto_arm2_a3g3f(b_atoms, s_atoms, ref_atoms, target_option=opt, clash_cutoff=3.0)
        exit_ok = int(ev["man_c1_rasa"] >= 0.40)
        graft_pass = int(exit_ok == 1 and gr["graft_0clash_ok"] == 1)
        row_out = {**r, **ev, **gr, "man_c1_exit_ok": exit_ok, "graft_pass": graft_pass, "rel_pdb_path": ""}
        if graft_pass == 1:
            dst_pdb = passing_pdbs_dir / f"{r['design_id']}.pdb"
            shutil.copy2(sp, dst_pdb)
            row_out["rel_pdb_path"] = f"passing_pdbs/{dst_pdb.name}"
        graft_rows.append(row_out)

    graft_rows.sort(
        key=lambda x: (-int(x["graft_pass"]), -int(x["graft_0clash_ok"]), -int(x["man_c1_exit_ok"]), int(x["graft_total_clash_3A"]), -float(x["distal_burial"]))
    )
    cc.write_lineage_tsv(work_dir / "m1_graft.tsv", graft_rows)
    passing_rows = [x for x in graft_rows if int(x["graft_pass"]) == 1]
    cc.write_lineage_tsv(work_dir / "m1_passing.tsv", passing_rows)

    summary = {
        "track": "M1",
        "gpu": gpu_name,
        "vram_mib": vram_mib,
        "wall_sec": round(time.time() - t_start, 2),
        "gen_wall_sec": round(gen_sec, 2),
        "n_backbones_total": len(bb_rows),
        "n_rfd4_opt1a": sum(1 for x in bb_rows if x["gen_arm"] == "arm1a_rfd4" and x["target_option"] == "opt1a"),
        "n_rfd4_opt1b": sum(1 for x in bb_rows if x["gen_arm"] == "arm1a_rfd4" and x["target_option"] == "opt1b"),
        "n_cpx_opt1a": sum(1 for x in bb_rows if x["gen_arm"] == "arm1b_complexa" and x["target_option"] == "opt1a"),
        "n_cpx_opt1b": sum(1 for x in bb_rows if x["gen_arm"] == "arm1b_complexa" and x["target_option"] == "opt1b"),
        "n_cpx_self_000_ok": sum(1 for x in mpnn_rows if x["sequence_track"] == "complexa_self" and int(x["hygiene_000_ok"]) == 1),
        "n_graft_evaluated": len(graft_rows),
        "n_exit_ok": sum(1 for x in graft_rows if int(x["man_c1_exit_ok"]) == 1),
        "n_0clash_ok": sum(1 for x in graft_rows if int(x["graft_0clash_ok"]) == 1),
        "n_graft_pass": len(passing_rows),
        "n_graft_pass_rfd4": sum(1 for x in passing_rows if x["gen_arm"] == "arm1a_rfd4"),
        "n_graft_pass_complexa": sum(1 for x in passing_rows if x["gen_arm"] == "arm1b_complexa"),
        "n_graft_pass_opt1a": sum(1 for x in passing_rows if x["target_option"] == "opt1a"),
        "n_graft_pass_opt1b": sum(1 for x in passing_rows if x["target_option"] == "opt1b"),
    }
    (work_dir / "m1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log(f"M1 summary: {json.dumps(summary)}")

    # Package output tar
    with tarfile.open(out_tar, "w:gz") as tf:
        for fn in ("m1_backbones.tsv", "m1_mpnn.tsv", "m1_graft.tsv", "m1_passing.tsv", "m1_summary.json"):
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
