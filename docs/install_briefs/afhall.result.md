# Result: AFhall install (2026-11-20) -- DONE_WITH_CONCERNS (licence unclear, no PyRosetta)

## What it is
dmitropher/af2_multistate_hallucination ("AFhall"): AF2 MCMC sequence hallucination (Wicky, Milles, Courbet et al. 2022 lineage), single/multistate, positive/negative design of oligomers, repeat proteins. Entry point `AF2_multistate_hallucination.py`. Pure AF2 (DeepMind code + params), no MSA, no databases.

## Versions actually installed
- AFhall commit a4e07011062978368629dfd34ccfc8ea32d6801b (main HEAD, 2022-12-19, last push 2022-12-19), clone <DATA_ROOT>/pd/tools/afhall (4 files patched locally, see below)
- DeepMind alphafold v2.3.2 code (tarball, <DATA_ROOT>/pd/tools/alphafold_dm, editable install, Apache-2.0)
- env <DATA_ROOT>/miniforge3/envs/afhall: Python 3.10, jax/jaxlib 0.4.34 + jax-cuda12-plugin 0.4.34 (nvidia-cublas 12.8.5.5, cuda-runtime 12.8.90, nvcc 12.8.93 capped <12.9; nvrtc resolved to 12.9.86 and cudnn 9.28 but works), tensorflow-cpu 2.15.1, dm-haiku 0.0.13, numpy 1.26.4, biopython 1.81, openmm 8.1.1 (PyPI wheel) + pdbfixer 1.12 (conda-forge, no deps; pip warns it wants openmm>=8.2, import works), chex 0.1.90, scipy 1.15.3
- Params REUSED, not re-downloaded: <DATA_ROOT>/pd/weights/af2 (AF2 2022-12-06, CC BY 4.0), `params -> .` symlink; env hook sets AF2_DATA_DIR and AF2_CODE_DIR, XLA_PYTHON_CLIENT_PREALLOCATE=false.

## Licence (checked BEFORE use)
**The repo has NO licence** (no LICENSE file in the tree, GitHub API `license: null`, README silent). Default copyright applies: all rights reserved, so no explicit permission to use/copy/modify. Authors are UW (bwicky, lmilles); the repo owner is dmitropher. Used here only for an install + 10-step smoke test. Open question for the user: accept internal non-commercial research use at own risk, or ask the author for a licence/permission before real design runs. Dependencies: DeepMind alphafold Apache-2.0, AF2 params CC BY 4.0.

## PyRosetta / databases
- Not needed for the default path: losses `plddt, ptm, pae, dual, pae_asym, aspect_ratio` and PDB output run without PyRosetta. No sequence databases, no MSA, no hhsearch/kalign.
- PyRosetta (not obtainable: licence-gated channel, /opt/soft Rosetta has no PyRosetta) is imported at module level in 3 places. Patched to optional. UNAVAILABLE without it: `--silent` output, rosetta_losses (cyclic symmetry, SAP, helical-axis), `generate_af2h.py` (resfile generator; write .af2h by hand, format in README), `tests/test_rosetta_losses.py`. `dual_dssp` needs `mkdssp`, `tmalign*` losses need a `TMalign` binary: both untested, not installed. Amber relax (`--amber_relax 1`) untested (CPU openmm).

## Local patches (scripts/server/afhall_patch.py, idempotent, no scientific logic changed)
1. `modules/af2_net.py`: hard-coded UW paths (/projects/ml/alphafold...) -> env vars AF2_CODE_DIR / AF2_DATA_DIR.
2. `af2_multistate_util.py`, `modules/rosetta_losses.py`: `import pyrosetta` in try/except (and the homog-dependent transform_decomposition import).
3. `modules/af2_net.py`: AF2 v2.3 API fixes (make_msa_features takes `parsers.Msa`; `predict(feat, random_seed=...)`). AFhall was written for AF2 <= v2.2.
4. alphafold_dm itself: `simtk.openmm` -> `openmm` namespace (same as DeepMind's docker/openmm.patch) in alphafold/relax (done in install_afhall.sh).
Check `git -C <DATA_ROOT>/pd/tools/afhall diff` for the exact diff. Wrong-turn note: first patch of the git-hash path was wrong and was removed (original path was already correct).

## Commands
- Install: `bash <DATA_ROOT>/protein-design/scripts/server/install_afhall.sh` (setsid nohup, log <DATA_ROOT>/logs/install_afhall.log; resumable). Attempts/fixes: openmm conda build pulled a useless 680 MB cudatoolkit -> PyPI wheel (8.1.2 has no wheel, used 8.1.1); simtk namespace; verify step needs JAX_PLATFORMS=cpu.
- Smoke: `flock -s <DATA_ROOT>/tmp/gpu.lock bash scripts/server/smoke_afhall.sh` (log <DATA_ROOT>/logs/smoke_afhall.log; run dir <DATA_ROOT>/pd/runs/install_tests/afhall). The script refuses to run if <20 GB GPU memory free or a GPU process belongs to another user.
- **Run command (after `conda activate afhall`):**
  `CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143 python <DATA_ROOT>/pd/tools/afhall/AF2_multistate_hallucination.py --oligo AB+ --L 10,10 --amber_relax 0 --steps 10 --recycles 1 --out <run_dir>/name`
  Always under `flock -s <DATA_ROOT>/tmp/gpu.lock`. Outputs `<out>_models/` (one PDB per accepted step + `<out>.out` score table + run_args.json).

## Smoke test result: PASSED (tiny hallucination, not a design benchmark)
nvidia-smi before: 23 MiB used, no compute process. Hetero-dimer `AB+`, 10+10 aa random seed, loss `dual`, model_4_ptm, 1 recycle, 1 MSA cluster, 10 MCMC steps, no relax. JAX backend `gpu`. First prediction 36.0 s (XLA compile), later 0.8-1.0 s each. 6 accepted-step PDBs written (chain A 10 aa / B 10 aa, 20 CA), score table `smoke.out` has loss/plddt/ptm/pae per step. Sane for 20 random residues: loss 0.63 -> 0.62, pLDDT 0.70-0.73, pTM ~0.05, PAE ~15 A (no fold expected in 10 steps). Not tested: GPU memory peak, longer runs, amber relax, multistate `AB+,AA-`, `--seq` seeding with a real binder/target template (AFhall has no native fixed-target binder mode: it hallucinates all chains; design against a fixed target would need a custom loss or seeding with --seq and a resfile; not evaluated).

## Notes
- AF2 param extraction: the shared tar assembly (`.tar.new`, size 5,587,968,000 = expected) finished but nothing extracted it (install_af2 had been terminated, waiter was blocked); I extracted all 15 npz into <DATA_ROOT>/pd/weights/af2 (via tmp dir, no overwrite). The stale 52 MB `alphafold_params_2022-12-06.tar` partial file and `.tar.new` are still there; the af2 step 5 would find the npz and skip.
- No Factor C sequence or MS data used or written anywhere.
