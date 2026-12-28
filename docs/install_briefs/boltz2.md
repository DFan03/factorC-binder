# Brief: install Boltz-2 -- tool id boltz2
Model: sonnet agent (installer).
## Objective
Boltz v2.2.1 (Boltz-2 weights) in env `boltz2`, weights pre-downloaded via hf-mirror so the code never touches huggingface.co, one public prediction in no-MSA mode. Licence: MIT code and weights (re-confirm LICENSE and README text in the tag).
## Paths
tool: <DATA_ROOT>/pd/tools/boltz2 (git clone --depth 1 --branch v2.2.1 https://github.com/jwohlwend/boltz.git; report commit) | weights/cache: <DATA_ROOT>/pd/weights/boltz2 (= BOLTZ_CACHE) | env: <DATA_ROOT>/miniforge3/envs/boltz2
## Commands
1. `conda create -y -n boltz2 python=3.11 pip`; activate.d hook: HF vars + `export BOLTZ_CACHE=<DATA_ROOT>/pd/weights/boltz2`.
2. `pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126`; then `pip install --progress-bar off -e "<DATA_ROOT>/pd/tools/boltz2[cuda]"` (pins numpy<2, gemmi 0.6.5, pytorch-lightning 2.5.0, cuequivariance_ops_cu12). `pip check`. If cuequivariance wheels fail on glibc 2.31 (wheels are manylinux_2_28, expected ok) or torch mismatch: report; fallback allowed = torch 2.14.1+cu126 (same as env torch); do not drop [cuda] silently, report speed impact.
3. Weights: boltz hardcodes huggingface.co and model-gateway.boltz.bio; instead download with wget -c into BOLTZ_CACHE (file names exactly as in src/boltz/main.py of the clone): from https://hf-mirror.com/boltz-community/boltz-2/resolve/main/{boltz2_conf.ckpt (2,286,561,469 B), boltz2_aff.ckpt (2,062,139,170 B), mols.tar (1,855,662,080 B)} and https://hf-mirror.com/boltz-community/boltz-1/resolve/main/ccd.pkl. Extract mols.tar into BOLTZ_CACHE/mols as main.py does (read the code, mirror its checks so it skips downloading). Record sha256.
## Smoke test (public only)
nvidia-smi first. Input YAML in <DATA_ROOT>/pd/runs/install_tests/boltz2: protein chain A = ubiquitin (MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG) with `msa: empty`. Run `boltz predict in.yaml --out_dir out --accelerator gpu --devices 1 --recycling_steps 1 --sampling_steps 50 --diffusion_samples 1 --num_workers 4` (NO --use_msa_server; check --help). Confirm the process attempts no network downloads (strace not available: instead set HF_HUB_OFFLINE=1 and unset proxies; if it tries to download it will fail visibly).
## Acceptance
pip check clean; confidence json + cif written; mean pLDDT printed; CA RMSD vs 1UBQ (structure fetched on Mac) reported (single-seq quality can be mediocre: report the number, do not tune); weights sizes match; runtime/GPU memory reported. Also report whether `boltz predict` yaml accepts `constraints: bond` (docs/prediction.md in clone) and quote the glycan-relevant lines; do not test glycans.

## Boundaries (hard rules, from CLAUDE.md; read <HOME>/Desktop/protein-design/CLAUDE.md first)
- Server only via `mac "ssh -o BatchMode=yes work '<cmd>'"`. No sudo ever. Write only inside <DATA_ROOT> (tmp: <DATA_ROOT>/tmp, never /tmp). Never list/enter other folders in /data or /home.
- Do not kill another user's job. Server address/IP/location may be written freely (2026-11-30). UTC in logs.
- No company or Factor C sequences or structures anywhere: smoke tests use ONLY the public example named here. Never use any MSA server flag (sends sequences to the internet).
- Script discipline: write scripts/server/install_boltz2.sh in the repo (Mac), run `scripts/sync_to_server.sh`, verify the file is non-empty on the server (`wc -l`), THEN start it in a SEPARATE ssh call: `setsid nohup bash <DATA_ROOT>/protein-design/scripts/server/install_boltz2.sh > <DATA_ROOT>/logs/install_boltz2.log 2>&1 < /dev/null &`. Then reconnect in a new ssh call and confirm the process is alive and the log grows (tail -n 20). Script must be resumable (skip finished steps), print "[time UTC] STEP n/N", log to <DATA_ROOT>/logs/install_boltz2.log. Give the user `tail -f <DATA_ROOT>/logs/install_boltz2.log`.
- Report speed after the first minute of any big download and an ETA. If stuck (no progress ~2x expected step time) investigate, tell the user.
- Cap threads at 32 (`export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32`; make -j / pip build jobs <= 32).
- GPU tests: run `nvidia-smi` first; if any process of another user is on the GPU, STOP and report. Use `CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143`. One GPU test at a time; clean up GPU processes afterwards.
- Do NOT edit the existing env `torch`. Do not commit; do not touch other tools' folders.
- Errors: read traceback, hypothesis, fix, retest; max 2-3 attempts, then STOP and report (failed / tried / hypothesis). Do not work around blocks.
- Env activate.d hook (as in install_torch.sh): HF_HOME=<DATA_ROOT>/hf_cache, HF_ENDPOINT=https://hf-mirror.com. pip index is already the Tsinghua mirror (~/.config/pip/pip.conf); torch wheels come from https://download.pytorch.org/whl/cu126 with --index-url.
- Handoff: write docs/install_briefs/boltz2.result.md (Mac repo): what ran, exact versions (`pip freeze` head, git commit), weight sizes + sha256, smoke test output (paste), acceptance verdict, problems, licence check, time used. Also add the entry to docs/tools.md (create if missing; table: tool, version, commit, licence code/weights, env, path, test result, date).
