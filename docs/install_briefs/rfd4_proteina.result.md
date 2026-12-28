# Result: RFD4-Proteina install (tool id rfd4_proteina, env rfd4), 2026-11-20 UTC. Verdict: PASS (CUDA-12 profile works; generation smoke ran; DONE_WITH_CONCERNS, see below)

## What ran
- scripts/server/install_rfd4_proteina.sh (resumable; logs <DATA_ROOT>/logs/install_rfd4_proteina.log and ..._proteina2.log for the final re-run), scripts/server/smoke_rfd4_proteina.sh (log <DATA_ROOT>/logs/smoke_rfd4_proteina.log, run under `flock -s <DATA_ROOT>/tmp/gpu.lock`).
- Env <DATA_ROOT>/miniforge3/envs/rfd4 (Py 3.12, pip 26.2.2), tool <DATA_ROOT>/pd/tools/rfd4_proteina, weights in HF cache <DATA_ROOT>/hf_cache/hub/models--nvidia--RFD4-Proteina (HF_HOME set by the env hook; DATA_PATH=<DATA_ROOT>/pd/weights/rfd4_proteina/data_path; sha256 in <DATA_ROOT>/pd/weights/rfd4_proteina/sha256.txt).

## Versions
rfd4-proteina 0.0.3 at git commit bc004fe61811225b83ef5a815963dfed47dd3639 (tag v0.0.3 cloned 2026-11-20; the brief expected 6306a210dd17dcae8e4e0f381b5b74a719d9b30e: DIFFERENT, tag may have been moved or the brief was wrong; unresolved, tell the user). torch 2.14.1+cu126 (cuda build 12.6), tmol 0.2.0 + tmol-ops-cu12 0.2.0 (resolver respected the <0.3 pin), cuequivariance 0.13.0 (+ops-cu12 0.13.0, ops-torch-cu12 0.13.0, torch 0.13.0), atomworks 3.0.4, peft 0.21.3, hydra-core 1.3.8, biotite 1.6.0, numpy 2.5.5, uv 0.13.9. `pip check`: No broken requirements found.

## Weights
nvidia/RFD4-Proteina at the revision pinned in configs/inference.yaml, a06e2509c7033b010fc43614e9fd840303588502 (present on hf-mirror.com; the newer HF head was NOT used):
- model.safetensors 1742660596 B (1.74 GB) sha256 5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0
- config.json 7270 B sha256 154ea927ab8005b7eac2d047a792147fb4606ab4878e496aa8414b6b40dad368
(mirror download ~5 min; hashes are of the downloaded files, official hashes not compared). Benchmark data (data/benchmarks/*) ships in the clone; no extra download needed.

## Smoke test (GPU idle at start, shared lock, queue finished)
1. `rfd4-generate inputs=$T/data/benchmarks/monomer subset_to_examples=monomer-short num_replicates=1 seed=0 out_dir=... compile_lengths=null '~metrics'`: exit 0, 34 s wall, 6.0 GB host RSS. Output inference_samples/monomer-short/monomer-short_generated.cif (chain A, 100 residues). Sequence starts EEEEEEEEEEEEEEEEEEEEEEEEEEHEEEFEEKLEELEEAVEEEDVELVEEKLEELLEF: very Glu-rich, low complexity. A generation ran end to end, but its quality is not established (unconditional, 1 sample, seed 0, no metrics); do not read it as evidence of design quality.
2. Binder spec shipped in the repo (public 5o45 cropped, PD-L1 target, `contig: "50-120, /0, A17-131"`, backbone + sequence fixed on A): exit 0, 31 s, binder_0_generated.cif with chain A 115 aa (target) and chain B 93 aa designed binder (ATISDVSVSMGQTAVLTASLSTPEPDSNVAWKHESTGLVIPVRKTSSDGRFGVGRDGNDF...), a realistic-looking sequence. One atomworks WARNING about annotation re-derivation on sentinel insertion (benign so far, not investigated).
3. `import tmol, torch`: ok, torch.cuda.is_available() True. tmol scoring of a structure was NOT run (the quickstart gave no scoring command that I followed); only import and ops-cu12 presence were checked.
Acceptance: pip check clean, CIFs with sequence generated, no "CUDA 13 required" / missing-operator error, no cuequivariance fallback warning found in the logs (only a torch.jit.script FutureWarning), weights size and sha256 recorded. GPU peak memory not isolated (not measured).

## Glycan / covalent / ligand input (quotes from the clone's docs, not tested)
- docs/concepts/conditioning.md l.112: "annotated CIFs for anything with a ligand, metal, covalent modification, or non-canonical residue, rather than relying on a format that drops this information."
- docs/how-to/input_prep/index.md l.119-121: "Read [Conditioning] before conditioning anything with a ligand, metal, covalent modification, or non-canonical residue: those couplings are enforced during input validation ..."
- docs/architecture/expanded-chemistry.md l.41-45: "Glycans fall to **68.6%**." (identity recovery of the latent with cleared identity) and "**160 of 229 tokens are NAG**. Always choosing NAG would score **69.9%**". I.e. glycans are in the training vocabulary (developer-guide: "PDB glycans ... 15%"), NAG dominates, and the latent does no better than always guessing NAG. No documented glycan design workflow (no Asn-glycan syntax) was found. Glycan support = input via annotated CIFs (docs/reference/annotations.md, "Supported annotations"); a glycan test is the user's decision.

## Problems / deviations
1. The first uv run (4.6 h in the old process, then SIGSTOPped for the predictions) was slow (~1 MB/s from the Tsinghua mirror for the big nvidia wheels), the coordinator judged it stalled; killed it and its parent script (own pids 3954769, 3953734). Rerun with UV_HTTP_TIMEOUT=120, UV_HTTP_RETRIES=5, a 4-try loop, and `--extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match` so the nvidia/torch wheels come from download.pytorch.org: ~10 MB/s, finished in ~15 min (uv cache reused). Pins came out as intended (torch 2.14.1+cu126, tmol 0.2.0).
2. `sha256sum -L` is not valid on this server: script aborted after the weights download; flag removed, rerun skipped finished steps.
3. Commit differs from the brief (above).
4. No glycan or tmol-scoring test; no AF2/OF3 refolding (not installed, as planned).

## Licence check
LICENSE in clone: "BSD 3-Clause License" (code). Weights: HF card BSD-3 per the brief (not re-read here). tmol BSD-3.

## Time
About 20 min active after the restart (install ~15 min, weights 5 min, smoke ~1.5 min); the earlier paused install had run 4.6 h.
