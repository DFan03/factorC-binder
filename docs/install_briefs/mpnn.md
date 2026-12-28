# Brief: install ProteinMPNN + LigandMPNN -- tool id mpnn
Model: sonnet agent (installer).
## Objective
Env `mpnn` with both original repos and all weights; LigandMPNN's `run.py` also runs the original ProteinMPNN models. Licence MIT for code and weights (LigandMPNN README line 3: "code and model parameters are available under the MIT license"; ProteinMPNN repo MIT; re-confirm LICENSE files).
## Paths
tools: <DATA_ROOT>/pd/tools/LigandMPNN (git clone --depth 1 https://github.com/dauparas/LigandMPNN.git; expected HEAD 26ec57ac976ade5379920dbd43c7f97a91cf82de, no tags) and <DATA_ROOT>/pd/tools/ProteinMPNN (git clone --depth 1 --branch v1.0.1 https://github.com/dauparas/ProteinMPNN.git; v1.0.1 tag = 905b0081f3aa3404d7ac22174bc25710f9995ff8) | weights: <DATA_ROOT>/pd/weights/mpnn/{ligandmpnn_model_params,proteinmpnn_repo} (ProteinMPNN repo weights stay in its clone: vanilla_model_weights, soluble_model_weights, ca_model_weights; symlink or note the path) | env: <DATA_ROOT>/miniforge3/envs/mpnn
## Commands
1. `conda create -y -n mpnn python=3.11 pip`.
2. `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126`; then `pip install numpy==1.26.4 biopython ProDy==2.4.1 scipy ml-collections dm-tree==0.1.8` (do NOT use LigandMPNN's requirements.txt verbatim: it pins torch 2.2.1, numpy 1.23.5 and CUDA-12.1 nvidia-* wheels; if ProDy fails to build on 3.11, report). `pip check`.
3. `cd LigandMPNN && bash get_model_params.sh <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params` (files.ipd.uw.edu reachable). The script uses wget -q and silently fails: afterwards check every expected .pt is non-empty and loads with `torch.load`. Record sizes/sha256 (total expected ~0.3 GB, A).
## Smoke test (public only; no network)
nvidia-smi first. In LigandMPNN dir: `python run.py --model_type ligand_mpnn --pdb_path inputs/1BC8.pdb --out_folder <DATA_ROOT>/pd/runs/install_tests/mpnn/lig --checkpoint_ligand_mpnn <weights>/ligandmpnn_v_32_010_25.pt --number_of_batches 2`; also `--model_type protein_mpnn --checkpoint_protein_mpnn <weights>/proteinmpnn_v_48_020.pt`; also run ProteinMPNN's own `protein_mpnn_run.py --pdb_path <repo>/inputs/PDB_monomers/pdbs/5L33.pdb --pdb_path_chains A --out_folder ... --num_seq_per_target 2 --sampling_temp 0.1 --seed 37 --batch_size 1` (check the repo's examples/ scripts for the exact layout).
## Acceptance
three runs finish and write FASTA with scores; native sequence recovery for 1BC8 / 5L33 plausible (>0.35 at T=0.1, A); GPU used (device cuda; report); pip check clean; list weights with sizes. Note in the result file if torch 2.7.1 vs the pinned 2.2.1 changes results (it should not).

## Boundaries (hard rules, from CLAUDE.md; read <HOME>/Desktop/protein-design/CLAUDE.md first)
- Server only via `mac "ssh -o BatchMode=yes work '<cmd>'"`. No sudo ever. Write only inside <DATA_ROOT> (tmp: <DATA_ROOT>/tmp, never /tmp). Never list/enter other folders in /data or /home.
- Do not kill another user's job. Server address/IP/location may be written freely (2026-11-30). UTC in logs.
- No company or Factor C sequences or structures anywhere: smoke tests use ONLY the public example named here. Never use any MSA server flag (sends sequences to the internet).
- Script discipline: write scripts/server/install_mpnn.sh in the repo (Mac), run `scripts/sync_to_server.sh`, verify the file is non-empty on the server (`wc -l`), THEN start it in a SEPARATE ssh call: `setsid nohup bash <DATA_ROOT>/protein-design/scripts/server/install_mpnn.sh > <DATA_ROOT>/logs/install_mpnn.log 2>&1 < /dev/null &`. Then reconnect in a new ssh call and confirm the process is alive and the log grows (tail -n 20). Script must be resumable (skip finished steps), print "[time UTC] STEP n/N", log to <DATA_ROOT>/logs/install_mpnn.log. Give the user `tail -f <DATA_ROOT>/logs/install_mpnn.log`.
- Report speed after the first minute of any big download and an ETA. If stuck (no progress ~2x expected step time) investigate, tell the user.
- Cap threads at 32 (`export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32`; make -j / pip build jobs <= 32).
- GPU tests: run `nvidia-smi` first; if any process of another user is on the GPU, STOP and report. Use `CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143`. One GPU test at a time; clean up GPU processes afterwards.
- Do NOT edit the existing env `torch`. Do not commit; do not touch other tools' folders.
- Errors: read traceback, hypothesis, fix, retest; max 2-3 attempts, then STOP and report (failed / tried / hypothesis). Do not work around blocks.
- Env activate.d hook (as in install_torch.sh): HF_HOME=<DATA_ROOT>/hf_cache, HF_ENDPOINT=https://hf-mirror.com. pip index is already the Tsinghua mirror (~/.config/pip/pip.conf); torch wheels come from https://download.pytorch.org/whl/cu126 with --index-url.
- Handoff: write docs/install_briefs/mpnn.result.md (Mac repo): what ran, exact versions (`pip freeze` head, git commit), weight sizes + sha256, smoke test output (paste), acceptance verdict, problems, licence check, time used. Also add the entry to docs/tools.md (create if missing; table: tool, version, commit, licence code/weights, env, path, test result, date).
