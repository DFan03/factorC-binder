# Brief: install Chai-1 (chai-lab) -- tool id chai1
Model: sonnet agent (installer). Director: see docs/install_plan.md.
## Objective
Working Chai-1 v0.6.1 on the A100 in env `chai1`, weights local, single-sequence (no MSA) folding verified on a public example. Licence: Apache-2.0 code AND weights per README (re-confirm text of README "Licence" section and LICENSE in the cloned tag; note any deviation and stop).
## Paths
tool: <DATA_ROOT>/pd/tools/chai1 (git clone --depth 1 --branch v0.6.1 https://github.com/chaidiscovery/chai-lab.git; expected commit 8d5ac0f93e9b6ea4c3a6545c253a6381c0f3694b, report actual) | weights: <DATA_ROOT>/pd/weights/chai1 | env: <DATA_ROOT>/miniforge3/envs/chai1
## Commands (put in the script)
1. `conda create -y -n chai1 python=3.11 pip`; activate.d hook with HF vars plus `export CHAI_DOWNLOADS_DIR=<DATA_ROOT>/pd/weights/chai1`.
2. `pip install --progress-bar off torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126` (if 2.7.1 cu126 missing, take the highest 2.7.x; do not go above 2.7.1, repo requirements.in says 2.3.1-2.7.1 confirmed).
3. `pip install --progress-bar off -e <DATA_ROOT>/pd/tools/chai1` (reads requirements.in; rdkit==2025.09.6 pinned) then `pip check`.
4. Weights are fetched by chai_lab on first use from chaiassets.com into CHAI_DOWNLOADS_DIR (reachable, verified by HEAD). Pre-fetch with a resumable `wget -c` into the SAME paths: `$B/conformers_v1.apkl`, `$B/models_v2/{trunk,feature_embedding,bond_loss_input_proj,token_embedder,diffusion_module,confidence_head}.pt`, `$B/esm2/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt` with B=https://chaiassets.com/chai1-inference-depencencies, target layout downloads/{conformers_v1.apkl,models_v2/*.pt,esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt} (check paths.py/esm.py in the clone for exact names; component list is in chai_lab/chai1.py). Expected sizes: ESM 5,678,940,466 B; trunk 633,042,135; diffusion_module 476,546,304; confidence_head 55,259,496; conformers 124,726,115 (compare with Content-Length). Total about 7.5 GB; check free disk first (15 TB free).
## Smoke test (public only)
nvidia-smi first. `mkdir <DATA_ROOT>/pd/runs/install_tests/chai1`; FASTA with human ubiquitin (1UBQ, 76 aa: MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG) as `>protein|name=ubq`; run `chai-lab fold ubq.fasta out --num-trunk-recycles 1 --num-diffn-timesteps 50 --num-diffn-samples 1` (check `chai-lab fold --help` for exact flags; NO --use-msa-server).
## Acceptance
(a) pip check clean; (b) output .cif exists; (c) CA RMSD to PDB 1UBQ (download from RCSB on <WORKSTATION>/Mac side, NOT server needed: fetch on the Mac, copy to server) < 2 A, or at least mean pLDDT/ptm printed and structure plausible; (d) runtime and GPU memory reported; (e) all weight files present with the expected sizes; (f) log has no download from api.colabfold.com.
## Extra, report only (do not run): does the clone's README/docs show the glycan input syntax? Quote it in the result file.

## Boundaries (hard rules, from CLAUDE.md; read <HOME>/Desktop/protein-design/CLAUDE.md first)
- Server only via `mac "ssh -o BatchMode=yes work '<cmd>'"`. No sudo ever. Write only inside <DATA_ROOT> (tmp: <DATA_ROOT>/tmp, never /tmp). Never list/enter other folders in /data or /home.
- Do not kill another user's job. Server address/IP/location may be written freely (2026-11-30). UTC in logs.
- No company or Factor C sequences or structures anywhere: smoke tests use ONLY the public example named here. Never use any MSA server flag (sends sequences to the internet).
- Script discipline: write scripts/server/install_chai1.sh in the repo (Mac), run `scripts/sync_to_server.sh`, verify the file is non-empty on the server (`wc -l`), THEN start it in a SEPARATE ssh call: `setsid nohup bash <DATA_ROOT>/protein-design/scripts/server/install_chai1.sh > <DATA_ROOT>/logs/install_chai1.log 2>&1 < /dev/null &`. Then reconnect in a new ssh call and confirm the process is alive and the log grows (tail -n 20). Script must be resumable (skip finished steps), print "[time UTC] STEP n/N", log to <DATA_ROOT>/logs/install_chai1.log. Give the user `tail -f <DATA_ROOT>/logs/install_chai1.log`.
- Report speed after the first minute of any big download and an ETA. If stuck (no progress ~2x expected step time) investigate, tell the user.
- Cap threads at 32 (`export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32`; make -j / pip build jobs <= 32).
- GPU tests: run `nvidia-smi` first; if any process of another user is on the GPU, STOP and report. Use `CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143`. One GPU test at a time; clean up GPU processes afterwards.
- Do NOT edit the existing env `torch`. Do not commit; do not touch other tools' folders.
- Errors: read traceback, hypothesis, fix, retest; max 2-3 attempts, then STOP and report (failed / tried / hypothesis). Do not work around blocks.
- Env activate.d hook (as in install_torch.sh): HF_HOME=<DATA_ROOT>/hf_cache, HF_ENDPOINT=https://hf-mirror.com. pip index is already the Tsinghua mirror (~/.config/pip/pip.conf); torch wheels come from https://download.pytorch.org/whl/cu126 with --index-url.
- Handoff: write docs/install_briefs/chai1.result.md (Mac repo): what ran, exact versions (`pip freeze` head, git commit), weight sizes + sha256, smoke test output (paste), acceptance verdict, problems, licence check, time used. Also add the entry to docs/tools.md (create if missing; table: tool, version, commit, licence code/weights, env, path, test result, date).
