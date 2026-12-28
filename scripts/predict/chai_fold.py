#!/usr/bin/env python3
"""Chai-1 driver (chai1 env): one construct, several seeds, local inputs only (no MSA/template server)."""
import argparse
import re
from pathlib import Path

import numpy as np
from chai_lab.chai1 import run_inference

ap = argparse.ArgumentParser()
ap.add_argument("--fasta", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--restraints", type=Path)
ap.add_argument("--msa-dir", type=Path, help="dir of <sha256(seq)>.aligned.pqt (local MSAs)")
ap.add_argument("--seeds", type=int, nargs="+", required=True)
ap.add_argument("--samples", type=int, default=5)
a = ap.parse_args()

for seed in a.seeds:
    d = a.out / f"seed-{seed}"
    if (d / "SEED_DONE").exists():
        continue
    d.mkdir(parents=True, exist_ok=True)
    cands = run_inference(
        fasta_file=a.fasta, output_dir=d, use_esm_embeddings=True,
        use_msa_server=False, use_templates_server=False, msa_directory=a.msa_dir,
        constraint_path=a.restraints, num_trunk_recycles=3, num_diffn_timesteps=200,
        num_diffn_samples=a.samples, seed=seed, device="cuda:0", low_memory=True)
    for i, p in enumerate(cands.cif_paths):  # run_inference does not save PAE: keep it for analyse.py
        k = int(re.search(r"model_idx_(\d+)", p.name).group(1))
        np.save(d / f"pae.model_idx_{k}.npy", cands.pae[i].float().cpu().numpy())
    (d / "SEED_DONE").touch()
