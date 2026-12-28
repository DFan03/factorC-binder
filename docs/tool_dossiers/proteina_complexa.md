# Proteina-Complexa Dossier (candidate generator for glycan-binder design, ligand-target model)

**STATUS: SUGGESTION, written by `Si · Silicon` from public sources only, NOT yet human-checked (2026-11-26). Nothing was installed or run on `work`. Decision line: use the `NV-Proteina-Complexa-Ligand-Target-160M-v1` checkpoint (`complexa_ligand.ckpt` + `complexa_ligand_ae.ckpt`) as a GENERATOR only, through a minimal Python 3.12 env (torch 2.7.0+cu126, torch-scatter, atomworks 3.0.4, graphein 1.7.7 --no-deps; skip ProDy, JAX, tmol, rc-foundry, modin/ray), and replace the repo's RF3 oracle, its hard-coded Cys-only MPNN omission and its eval backend with our own AF3 + LigandMPNN code; the paper's carbohydrate workflow (RF3 pose fed back to the generator after every search step, pocket-burial reward, Tmol H-bond reward) is NOT in the public repo, so it cannot be reproduced as published. Top blockers for the human check: (1) glycan target-file preparation (bonds, atom names, heavy atoms only, centered) is undocumented for multi-residue sugars; (2) the repo's multi-job launcher forces `CUDA_VISIBLE_DEVICES=<job_id>` (breaks on our single shared GPU); (3) no amino-acid restriction exists at generation (0 Cys / 0 Pro must be enforced by us); (4) ProDy 2.6.1 has only a glibc>=2.35 wheel for cp312 (not imported by the code, skip it); (5) AF3 weight terms on `/opt/soft` are outside this dossier and need a legal check.**

- **Repository:** `https://github.com/NVIDIA-Digital-Bio/Proteina-Complexa` @ pinned commit `618a5a0b34a5b038e8c124315f395273d71537ff` (HEAD of default branch on 2026-11-26; merge of PR #67 dated 2026-11-11; `pyproject.toml:3` version 1.1.0; no git tags exist). Every `file:line` below refers to this SHA.
- **Weights:** HF `nvidia/NV-Proteina-Complexa-Ligand-Target-160M-v1`, repo sha `bc90c8b2c701ceb52d5faef72600b6b5be880244` (lastModified 2026-03-15; queried via the HF API 2026-11-26). Files: `complexa_ligand.ckpt` 1,790,554,392 B, LFS sha256 `8175213eac5ec6433fed1756d055ce3f867129bfdb033040e1a0560ca558bfe5`; `complexa_ligand_ae.ckpt` 4,100,184,649 B, LFS sha256 `898da17022cdeaaaea7caace41c8b6fe7bfcb78be4876b0113127eb9bb1527e6`. The same files are on NGC (`proteina_complexa_ligand` v1.0).
- **Primary publications:** (a) Didi, Zhang, Zhou, Reidenbach, ... Vahdat, Kreis, "Scaling Atomistic Protein Binder Design with Generative Pretraining and Test-Time Compute", arXiv 2603.27950 v1 (30 Mar 2026; ICLR 2026 oral; in-silico only; ligand model in Sec. 4, App. E, F, G.2.3, G.3, I.6/I.7/I.12, Table 14). (b) Didi, Reidenbach, ... Kreis, "Latent generative search unlocks de novo design of untapped biomolecular interactions at scale", bioRxiv 10.64898/2026.09.12.751118 v1 (PMC13596280, preprint, not peer reviewed, CC BY 4.0; wet lab incl. carbohydrate binders, Results section "De novo carbohydrate-antigen binders" and Methods "Carbohydrate binders").
- **Server compatibility (`work`):** Ubuntu 20.04 glibc 2.31, 1x A100-80GB (driver 570, CUDA <= 12.8), HF blocked (`HF_ENDPOINT=https://hf-mirror.com` works), user-space `<DATA_ROOT>/` only, no sudo, no Docker, no uv. The README says Ubuntu 20.04 "will throw GLIBC errors" and recommends Docker (README, Installation, Option 1 note); the concrete cause I found is in section 3.

---

## 0. What it is

- **Core mechanism:** La-Proteina style partially latent flow matching. Binder C-alpha coordinates are explicit; amino-acid identity and all other atoms of each residue are a per-residue continuous latent decoded by an autoencoder. A 14-layer, 768-dim, 12-head transformer denoiser (160M parameters) is conditioned on the target. For small-molecule targets the ligand is featurized per heavy atom (element one-hot, atom-name characters, charge, bond-order and bond-mask matrices, graph Laplacian positional encoding, 3D coordinates) and concatenated to the binder tokens (arXiv Sec. 3.2 p.5 "For small molecule targets, we featurize at the atomic level..."; App. G.2.3; repo `datasets/gen_dataset.py:735-775`, `configs/nn/local_latents_score_nn_160M_ligand_chainbreak.yaml:29-35`). Sequence and structure are co-generated, so no inverse folding is needed in the paper's pipeline.
- **Inputs -> outputs:** input = one ligand structure file (PDB/CIF, whole file is the ligand when `ligand_only: True`), a binder length (or range), a seed; optional search + reward. Output per sample = `job_<j>_n_<len>_id_<k>[_tag]` folder containing `<name>_binder.pdb` (binder only) and `<name>.pdb` (binder chain B + ligand, ligand chain id from the input file), plus `rewards_<config>_<job>.csv` (`generate.py:376-452`, `:578-700`).
- **Offline / telemetry check:** generation is local. Downloads happen only in `complexa download` (NGC API, IPD file server for RF3 and LigandMPNN weights, `storage.googleapis.com` for AF2 params, HF for ESM2/ESMFold; `env/download_startup.sh`). No call sends target data anywhere. `wandb` is imported only in training modules (`train.py`, `partial_autoencoder/*.py`); `.env_example:19-22` carries placeholder `GITLAB_TOKEN`, `WANDB_API_KEY`, `HF_TOKEN` (leave unset, set `WANDB_MODE=disabled`). Checkpoints are loaded with `torch.load(..., weights_only=False)` (`generate.py:216,228`), i.e. pickle: verify the sha256 values above before loading.

---

## 1. Licence and weights check

| Component | Exact licence | Commercial use allowed? | Source | Notes / blocker |
|---|---|---|---|---|
| Source code | Apache License 2.0 | Yes | `LICENSE:1-3` (points to `licenses/`), `licenses/license_code.txt:1-3` | Repo also ships third-party code: openfold (Apache-2.0), protein-docking (MIT), alphafold3-pytorch (MIT), ProteinMPNN (MIT), LigandMPNN (MIT), ColabDesign (Beer-ware) (`licenses/license_third_party.txt:6-11`). |
| Model weights (3 variants, incl. ligand) | NVIDIA Open Model License Agreement, "Version Release Date: April 28, 2025" | Yes per its preamble ("Models are commercially usable"; "NVIDIA does not claim ownership to any outputs") | `licenses/license_weights.txt:1-11`, `assets/model_card/overview.md:9-13`, HF card "ready for commercial use" | Conditions that matter: license ends if you bypass or reduce "technical limitation, safety guardrail or associated safety guardrail hyperparameter" (2.1); NVIDIA may update the agreement and you must comply or stop (2.1); you must follow NVIDIA Trustworthy AI terms (2.3); you indemnify NVIDIA for use of model and outputs (8); outputs and their use are your responsibility (2.4). The HF card links the June 2024 agreement text, the repo carries the April 2025 text: ask the human/legal which one governs. |
| Training/eval datasets (Teddymer etc.) | CC BY 4.0 | Yes (attribution) | `licenses/license_datasets.txt:1`; PLINDER, AFDB, PDB are inputs, see model card | Not needed for inference. |
| Models the pipeline calls | RF3 (IPD files server), AF2 params (Google, CC BY 4.0), ESM2/ESMFold (HF, MIT per their cards, not re-checked), LigandMPNN weights (IPD) | Not assessed here | `env/download_startup.sh` | We replace RF3 by local AF3. AF3 weights on `/opt/soft/alphafold3` are under DeepMind's own terms, which I have NOT read; they may exclude commercial use. Human must check before any AF3-scored result is used commercially. |
| Paper | bioRxiv preprint CC BY 4.0 | Yes | PMC13596280 front matter | |

---

## 2. Code-level audit: input options (pinned SHA `618a5a0`)

- **Entry points:** `pyproject.toml:64-67`: `complexa = proteinfoundation.cli.cli_runner:main`, `complexa-download`, `complexa-target`. Argparse parser: `cli/cli_runner.py:934-1325`. Subcommands: `design` (generate -> filter -> evaluate -> analyze), `generate`, `filter`, `evaluate`, `analyze`, `analysis`, `status`, `download`, `demo`, `init`, `target`, `validate`. Each stage is a Hydra app run as `python -m proteinfoundation.<stage> --config-path <abs> --config-name <stem> ++job_id=.. ++base_config_name=..` (`cli_runner.py:625-650`). All options below are Hydra `++key=value` overrides (never `--key value`), except the CLI flags in block J.
- **Hydra detail:** `generate.py` declares `config_path="../configs"` (relative to the package dir, `generate.py:533-537`), which does not exist in a checkout; only the CLI wrapper's `--config-path` makes it work. Direct `python -m` calls must pass `--config-path`.
- **What I read to build the table:** the ligand pipeline YAMLs (top, generate, evaluate, analyze, model_sampling, base_gen_data, ligand targets dict), `generate.py` (all), `filter.py` (all), `proteina.py:555-762`, `cli_runner.py:570-735, 807-1325, 2005-2048`, `datasets/gen_dataset.py:15-150, 604-925`, `rewards/base_reward.py:1-200`, `reward_utils.py` (all), `rf3_reward.py:1-460`, `search/best_of_n_search.py`, `search/beam_search.py:1-140`, `metrics/binder_metrics.py:100-330`, `metrics/inverse_folding_models.py:225-310`, `evaluation/binder_eval.py:70-330`, `utils/rf3_model.py:1-140`, docs INFERENCE.md and CONFIGURATION_GUIDE.md (all), EVALUATION_METRICS.md (headings + ligand sections), `skills/complexa-design/references/{pipelines,overrides,troubleshooting,hardware}.md`.
- **Defaults come from the YAML files, not from the docs;** the docs and skills disagree with the YAMLs in places (see section 5). Config path prefix used below: P = `configs/search_ligand_binder_local_pipeline.yaml`, G = `configs/pipeline/ligand_binder/ligand_binder_generate.yaml` (prefix `generation.`), S = `configs/pipeline/model_sampling.yaml` (merged under `generation.`), B = `configs/pipeline/base_gen_data.yaml`, T = `configs/targets/ligand_targets_dict.yaml`, E = `configs/pipeline/ligand_binder/ligand_binder_evaluate.yaml`, A = `.../ligand_binder_analyze.yaml`.

### 2A. Top-level (pipeline YAML P)

| Key | Type | Default | Meaning | Source | Suggested `[SUGGESTION]` |
|---|---|---|---|---|---|
| `run_name` | str | `search_ligand_binder_local` | Suffix of output dir `./inference/<config_name>_<task_name>_<run_name>` (relative to cwd) | P:21; `generate.py:60-66` | unique per run, e.g. `<date>_<target>` |
| `ckpt_path` | str | `./ckpts` | Directory with the flow checkpoint | P:22; `generate.py:81-119` | `<DATA_ROOT>/pd/weights/complexa/` |
| `ckpt_name` | str | `complexa_ligand.ckpt` | Flow-model file | P:23 | keep |
| `autoencoder_ckpt_path` | str | `./ckpts/complexa_ligand_ae.ckpt` | Full path to AE; must match the flow model | P:24 | `<DATA_ROOT>/pd/weights/complexa/complexa_ligand_ae.ckpt` |
| `lora.r / lora_alpha / lora_dropout / train_bias` | int/float/float/str | 32 / 64.0 / 0.0 / `none` | LoRA layers re-created before loading the ligand checkpoint. Comment in file: "required for the paper ligand model checkpoint - do not remove". `generate.py:217-229` raises if the checkpoint has LoRA keys and `lora.r` is unset; loading uses `strict=False`, so a mismatched config can load silently | P:29-33 | keep exactly |
| `ncpus_` | int | 24 | CPU workers for evaluation (`evaluate.py:342,554`) | P:38 | 16-32 per our CPU rule |
| `seed` | int | 5 | Base seed; effective seed = `seed + job_id` | P:39; `generate.py:74-76` | set explicitly, log it |
| `gen_njobs` / `eval_njobs` | int | 1 / 1 | Number of parallel jobs; each job gets GPU index `job_id` | P:40-41; `cli_runner.py:716-719` | keep 1 in the CLI (see block J); parallelism via our own processes with `++job_id`/`++gen_njobs` |
| `hydra.run.dir` | str | `./logs/hydra_outputs/<date>/<time>` | Hydra working/log dir (relative) | P:46-48 | point under the run folder |
| `env_vars` (not present in ligand P) | dict | absent | Injected into subprocess env (`cli_runner.py:243-285, 677-679`). Only AME sets `USE_V2_COMPLEXA_ARCH` | `search_ame_local_pipeline.yaml:22` | do not set for ligand (see 7.3) |
| `job_id`, `base_config_name`, `root_path`, `save_timing` | int/str/str/bool | 0 / hydra job name / null / true | `root_path` overrides the output directory (`generate.py:543-545`); `save_timing` writes `timing_<job>.csv` (`:733-740`) | `generate.py:540-545` | use `++root_path=<run dir>/inference` |

### 2B. Target, dataloader, conditioning (G, B, T)

| Key | Type | Default | Meaning | Source | Suggested |
|---|---|---|---|---|---|
| `generation.task_name` | str | `39_7V11_LIGAND` | Key into `target_dict_cfg` | G:14 | our glycan task key |
| `target_dict_cfg.<task>.source` | str | `ligand_targets` | Subfolder of `$DATA_PATH/target_data/` | T:3 | n/a if `target_path` set |
| `...target_filename` | str | `7v11_ligand_centered` | PDB stem | T:4 | |
| `...target_path` | str | `./assets/target_data/ligand_targets/7v11_ligand_centered.pdb` | Explicit file, wins over source/filename (`G:30`) | T:5 | absolute path under `<DATA_ROOT>/pd/inputs/...` |
| `...hotspot_residues` | list | `[null]` | Unused for ligand-only targets | T:6 | `[null]` |
| `...binder_length` | list[int] | `[100]` | 1 value = fixed length; 2 values = uniform `[min,max]` (`G:22-23`, `UniformInt` `gen_dataset.py:21-38`) | T:7 | `[40, 88]` (paper designs were < 10 kDa; the repo's own skill example uses 40-88 for a "bloodsugar" target, `skills/complexa-target/references/target_schema.md:241-253`) |
| `...pdb_id` | str | `7v11` | Metadata only (logging) | T:8 | omit / neutral name |
| `...ligand` | str or list | `OQO` | Residue name(s); ignored when `ligand_only: True` (`gen_dataset.py:617-618`); must be non-empty unless `ligand_only` (`:660-667`) | T:9 | any placeholder (e.g. `UNK`, as in the skill example); it is ignored when `ligand_only: True` |
| `...ligand_only` | bool | `True` | Whole file = ligand, no protein context | T:10 | `True` |
| `...SMILES` | str | drug SMILES | Used only when `use_bonds_from_file: False` to regenerate bonds with RDKit. Atom count/element mismatch against the file only logs a warning (`gen_dataset.py:753-765`), so a wrong atom order silently gives wrong bonds | T:11 | `null`; use bonds from file |
| `...use_bonds_from_file` | bool | `True` | Bonds read from the loaded atom array (`ligand.bonds`) | T:12; `gen_dataset.py:749-752` | `True`, and VERIFY the bond count after load (7.4) |
| `generation.dataloader.batch_size` | int | 16 (B:6 says 10, G:17 overrides) | Samples per forward pass; also inherited as `search.max_batch_size` (G:46) | G:17 | measure on the A100-80 first, start 8 |
| `...dataset.nres` (UniformInt `low/high/nsamples/endpoint`) | int | low=`binder_length[0]`, high=`binder_length[1]` or null, `nsamples: 2`, `endpoint: true` | Draws `nsamples` binder lengths; one ligand feature set is replicated per length | G:20-25 | `nsamples` = number of length draws; raise for production |
| `...dataset.nrepeat_per_sample` | int | 1 | Designs per drawn length | G:26; B:37 | |
| `...conditional_features` (`LigandFeatures`: `task_name, pdb_path, ligand, ligand_only, SMILES, use_bonds_from_file, pdb_id`) | list | see G | Builds ligand tensors; one ligand per dataset (`generate.py:666-690` "assume only one type of ligand") | G:27-34; `gen_dataset.py:604-691` | keep |
| `...transforms` (`CoordsTensorCenteringTransform`, `data_mode: ligand_only`) | list | centering on ligand | Centers `x_target` at its centroid (`datasets/transforms.py:3275`) | G:35-39 | keep |

### 2C. Sampling (S, merged into `generation.args` / `generation.model`)

| Key | Type | Default | Meaning | Source | Suggested |
|---|---|---|---|---|---|
| `generation.args.nsteps` | int | 400 | Flow integration steps (paper uses 400, arXiv App. G.4) | S:10 | 400 (production); smoke test may use 100 |
| `...args.self_cond` | bool | True | Self-conditioning | S:11; `proteina.py:577` | True |
| `...args.guidance_w` | float | 1.0 | CFG weight; `!= 1.0` is rejected unless `fold_cond` or `ag_ratio == 1` (`generate.py:127-139`) | S:12 | 1.0 (CFG unusable for ligand model) |
| `...args.ag_ratio` / `ag_ckpt_path` | float / str | 0.0 / null | Autoguidance; needs a second "bad" checkpoint | S:13-14 | 0.0 / null |
| `...args.save_trajectory_every` | int | 0 | Trajectory snapshots | S:15 | 0 |
| `...args.fold_cond` | bool | False | CAT-label fold conditioning (not in the ligand model) | S:16 | False |
| `generation.model.bb_ca.schedule` (`mode`, `p`) | str/float | `log`, 2.0 | Time schedule for C-alpha coordinates | S:24-26 | keep |
| `...bb_ca.gt` (`mode`, `p`, `clamp_val`) | | `1/t`, 1.0, null | Langevin scale term for C-alpha | S:27-30 | keep |
| `...bb_ca.simulation_step_params.sampling_mode` | str | `sc` | One of `vf, sc, vf_ss, vf_ss_sc_sn, vf_tsr` (`rdn_flow_matcher.py:348-354`) | S:32 | keep |
| `...sc_scale_noise` / `sc_scale_score` | float | 0.1 / 1.0 | Noise and score scaling of the stochastic sampler (>= 0 asserted `rdn_flow_matcher.py:355-356`); matches arXiv App. G.4 "noise scaling factors eta_x=0.1 and eta_z=0.1" | S:33-34 | 0.1 / 1.0; raising noise = the "sampling temperature" lever of the wet-lab paper (inferred, see 7.9) |
| `...t_lim_ode`, `t_lim_ode_below`, `tsr_k`, `tsr_sigma`, `center_every_step` | float/bool | 0.98, 0.02, 1.0, 1.0, False | Sampler switches | S:35-39 | keep |
| `generation.model.local_latents.*` | | schedule `power` p 2.0; gt `tan` 1.0; same step params | Same for the latent channel | S:42-58 | keep |
| `generation.n_recycle` | int | 0 | Recycling count passed to `predict_for_sampling` (`proteina.py:582`) | S:60 | 0 |

### 2D. Search (G:44-71)

| Key | Type | Default | Meaning / constraint | Source | Suggested |
|---|---|---|---|---|---|
| `search.algorithm` | str | `best-of-n` | `single-pass`, `best-of-n`, `beam-search`, `fk-steering`, `mcts` (`search/search_factory.py:12-35`) | G:45 | `best-of-n` first (arXiv App. I.7: best-of-N and beam search best on the 4 ligand targets, MCTS worst); `single-pass` with no reward for the dry run |
| `search.max_batch_size` | int | `${..dataloader.batch_size}` | Chunk size for replicated batches | G:46 | keep |
| `search.reward_threshold` | float/null | null | Drops lookahead samples below threshold (beam/FK/MCTS) | G:47 | null |
| `search.step_checkpoints` | list[int] | `[0,100,200,300,400]` | Search every K=100 steps; **last element must equal `nsteps`** or beam search raises (`beam_search.py:120-125`) | G:50 | keep; if `nsteps` changes, change this too |
| `search.best_of_n.replicas` | int | 2 | Replicas per drawn length; total designs = `nres.nsamples * nrepeat * replicas` (`best_of_n_search.py:39-52`) | G:54 | production: large (the paper's protein campaigns made ~27,000 candidates per task, wet-lab Methods) |
| `search.beam_search.{n_branch, beam_width, keep_lookahead_samples}` | int/int/bool | 4 / 4 / true | Output PDB count = `N*W*(B*S+1)` with lookaheads (`beam_search.py` docstring) | G:57-59 | paper defaults N=L=4, K=100 (Methods "Inference-time search"); each lookahead is scored by the oracle, so cost is huge with AF3 |
| `search.fk_steering.{n_branch, beam_width, temperature, keep_lookahead_samples}` | | 4 / 4 / 0.1 / true | FK steering | G:62-65 | optional |
| `search.mcts.{n_simulations, exploration_prob, exploration_constant, keep_lookahead_samples}` | | 20 / 0.5 / 1.0 / true | MCTS | G:68-71 | avoid (worst in App. I.7) |

### 2E. Reward model (G:77-139) and the oracle swap

| Key | Type | Default | Meaning | Source | Suggested |
|---|---|---|---|---|---|
| `reward_model._target_` | class | `CompositeRewardModel` | Sums `weight_i * model_i.total_reward`; folding models run before interface models (`base_reward.py:206+`, CONFIGURATION_GUIDE "CompositeRewardModel") | G:78 | keep wrapper |
| `reward_model.reward_models.rf3folding` (`RF3RewardRunner`: `ckpt_path`, `rf3_path`, `normalize_pae`, `reward_weights`; `dump_dir`, `verbose` default) | | env `RF3_CKPT_PATH`, `RF3_EXEC_PATH`; `normalize_pae: true`; `min_ipAE: -1.0`, all others 0.0 | Per sample it writes a temp PDB (binder chain B + ligand) and shells out to `rf3 fold inputs=<pdb> ckpt_path=.. out_dir=.. early_stopping_plddt_threshold=0` (500 s timeout) (`rf3_reward.py:246-300`, `reward_utils.py:64-160`). No ground-truth conformer or template is passed in the reward path. Reward options: `plddt, ipAE, min_ipAE, mean_min_ipAE, mean_ipAE, min_mean_ipAE, pAE, ipTM, pTM, ranking_score, has_clash, min_ipSAE, max_ipSAE, avg_ipSAE` (`rf3_reward.py:23-39`); PAE keys divided by 31 when normalised (`:41-48, 400-410`) | G:80-99 | DO NOT USE as is (RF3 not our oracle). Replace by a custom `BaseRewardModel` subclass `AF3RewardRunner` (see 6) referenced through `_target_`; keep `reward_weights.min_ipAE=-1` semantics |
| `tmol` (commented) | | commented out | README: "TMOL reward not supported for ligand binder / AME pipelines"; the paper's carbohydrate campaign used Tmol H-bond rewards (see section 5) | G:101-109; README "Known limitation" | leave off |
| `bioinformatics` (commented) | | commented out | shape complementarity, SASA, hydrophobicity; needs `sc` and `dssp` binaries not shipped | G:111-134 | leave off |
| `reward_model.weights` | dict | commented, default 1.0 each | Model-level weights | G:136-139 | use if we add a Cys/Pro penalty reward |
| `reward_model: null` | | n/a | If absent/null no reward model is built (`reward_utils.py:25-36`); then `compute_reward_from_samples` logs an error and returns zeros, so search selection is random (`reward_utils.py:90-97`) | | OK for `single-pass` dry run |

### 2F. Post-generation filter (G:144-148, `filter.py`)

| Key | Type | Default | Meaning | Source | Suggested |
|---|---|---|---|---|---|
| `filter.filter_samples_limit` | int | 1000 | Keep top-N by `total_reward` | G:145; `filter.py:163-181` | >= number generated (no pruning) |
| `filter.delete_non_top_n_samples` | bool | **true** (code default false) | When more samples than the limit exist, **deletes** non-selected sample directories (`filter.py:195-209`); else moves them to `filtered_out_samples/` | G:146 | **set false** |
| `filter.dedup_sequence` | bool | true | Drops duplicate `aatype` rows before ranking | G:147; `filter.py:148` | true |
| `filter.reward_threshold` | float/null | null | Applied only inside `if len(rows) > limit` (`filter.py:173-178`): ignored when below the limit | G:148 | do not rely on it |

### 2G. Refinement (G:153-161)

`refinement.algorithm: null` (G:154). `sequence_hallucination` uses ColabDesign/AF2 binder protocol (`search/sequence_hallucination.py`, imports JAX) and is not defined for ligand complexes. `[SUGGESTION]` keep `null`; the other keys (`enable_soft_optimization`, `enable_greedy_optimization`, `n_temp_iters`, `n_hard_iters`, `n_recycles`, `n_greedy_iters`, `greedy_percentage`: G:155-161) are inert.

### 2H. Evaluation (E) - RF3 + LigandMPNN backend (to be replaced)

| Key | Type | Default | Meaning | Source | Suggested |
|---|---|---|---|---|---|
| `protein_type` | str | `binder` | selects metric path | E:9 | keep |
| `input_mode` | str | `generated` | `generated` or `pdb_dir` | E:10 | `generated`, or `pdb_dir` to score our own files |
| `dryrun`, `show_progress` | bool | false, false | | E:11-12 | |
| `metric.compute_binder_metrics` | bool | true | refold + metrics | E:21 | true |
| `metric.binder_folding_method` | str | `rf3_latest` | Code accepts only `colabdesign` (rejected for ligands) or any string containing `rf3`; everything else raises (`binder_eval.py:96-116`). The YAML comment lists `boltz2_default`, `esmfold` which are NOT implemented (`binder_metrics.py:103-108, 263-290`) | E:24 | needs a new backend for AF3 (7.2) |
| `metric.sequence_types` | list | `[self, mpnn]` | `self` = Complexa's own sequence; `mpnn` = LigandMPNN redesign; `mpnn_fixed` = interface fixed | E:27; `binder_metrics.py:109-114` | `[self]` plus `[mpnn]` only as a comparison arm |
| `metric.num_redesign_seqs` | int | 2 | LigandMPNN samples per design (paper: 1 MPNN + 1 MPNN-FI, App. F) | E:30 | 2 |
| `metric.interface_cutoff` | float | 8.0 A | Interface residues for `mpnn_fixed` (paper: 6 A) | E:31 | 8.0 (or 6.0 to match paper) |
| `metric.inverse_folding_model` | str | `ligand_mpnn` | forced to `ligand_mpnn` for ligand targets (`binder_metrics.py:163-164`) | E:32 | keep |
| `metric.compute_esm_metrics` | bool | true | ESM2 pseudo-perplexity; loads `facebook/esm2_t33_650M_UR50D` from HF unless `ESM_DIR` points to a local hub cache (`evaluation/esm_eval.py:96-167`) | E:35 | false, or set `ESM_DIR` + `HF_HUB_OFFLINE=1` |
| `metric.ranking_criteria` | dict/null | null -> minimise `min_ipAE` | custom composite rank (`binder_eval.py` ranking) | E:37 | null |
| `metric.compute_pre_refolding_metrics` / `pre_refolding.{bioinformatics,tmol}` | bool | false | need `sc`/`dssp` binaries and tmol | E:42-45 | false |
| `metric.compute_refolded_structure_metrics` / `refolded.*` | bool | false | same | E:50-53 | false |
| `metric.compute_monomer_metrics`, `monomer_folding_models` | bool, list | true, `[esmfold]` | ESMFold weights from HF (`script_utils/download/download_esmfold_model.py`) | E:58-59 | false unless ESMFold cached offline |
| `compute_designability` / `designability_modes`; `compute_codesignability` / `codesignability_modes`; `compute_co_sequence_recovery` | bool/list | true `[ca]`; true `[ca, all_atom]`; false | monomer-ESMFold consistency | E:61-67 | follows monomer switch |
| `compute_novelty_pdb/afdb/afdb_rep_v4/..._maxlen512` | bool | all false | need foldseek + indexes | E:70-73 | false |
| `keep_folding_outputs` | bool | false | keep refolded PDBs | E:76 | true for our audit |
| (hard-coded) LigandMPNN call | | `--omit_AA "C"`, `--temperature 0.1`, ligandmpnn_v_32_010_25, `--ligand_mpnn_use_atom_context 1`, cutoff 8.0, side-chain context 0, relative path `./community_models/LigandMPNN/run.py` | **Pro is not omitted** (project rule needs `CP`); not configurable (`binder_metrics.py:190,236`, `inverse_folding_models.py:273-285`). `--seed` is appended to `base_command` after `command` was built, so it has no effect (`inverse_folding_models.py:291-297`) | | patch or bypass (7.1, 7.2) |
| (RF3 eval) ligand conformer | | `ground_truth_conformer_selection=[A]` | RF3 gets the ligand's internal geometry from the file in evaluation, not in the reward path (`utils/rf3_model.py:124-128`) | | matters for flexible glycans, see 4 |

### 2I. Analysis (A, `result_analysis/binder_analysis_utils.py:97-116`)

`result_type: ligand_binder` (A:9); `aggregation.limit: null` (A:13); `analysis_modes: [binder, monomer]` (A:15). Default success: `min_ipAE * 31 < 2.0` (A) AND `binder scRMSD_ca < 2.0 A` AND `ligand scRMSD_aligned_allatom < 5.0 A`. `[SUGGESTION]` do not use the repo analysis for decisions; recompute from our own AF3 outputs (thresholds were set for RF3 and drug-like ligands, see 4).

### 2J. CLI flags and environment

| Item | Default | Meaning | Source | Suggested |
|---|---|---|---|---|
| `complexa design <cfg> [--verbose/-v] [--steps ...] [++overrides]` | all 4 steps | full pipeline | `cli_runner.py:949-975` | use `generate` and `filter` only |
| `complexa generate/evaluate <cfg> --job-id N` | 0 | job index | `cli_runner.py:924-931` | one process per job, launched by us |
| **parallel launch** | | when `gen_njobs>1` the CLI starts one process per job and sets `CUDA_VISIBLE_DEVICES=str(job_id)` | `cli_runner.py:716-719` | **do not use** on a 1-GPU box: job 1 would see no GPU and override any `CUDA_VISIBLE_DEVICES`/`taskset` we set. Launch `python -m proteinfoundation.generate --config-path ... --config-name ... ++job_id=K ++gen_njobs=N` ourselves; each job takes `nsamples` slice `split_by_job` (`generate.py:239-275`) and seed `seed+K` |
| `complexa validate design <cfg>` | | checks paths/env | `cli_runner.py:1297-1325`, `cli/validate.py` | run first |
| `complexa download [--complexa-ligand] [--ligmpnn] [--esm2] [--rf3] [--all] [--status]` | wizard | fetches weights with `wget` | `cli_runner.py:1061-1112`, `env/download_startup.sh:234-364` | do NOT use on `work`; download by hand (3.4) |
| `complexa init [uv|docker] [--force]` | | creates `.env` from `.env_example` | `cli_runner.py:1118-1140, 1676-1735` | optional; set env by hand |
| env `DATA_PATH` | unset | base for `target_data/<source>/` (only if `target_path` is not set, `G:30`) | `.env_example:105` | set |
| env `RF3_CKPT_PATH`, `RF3_EXEC_PATH` | | resolved at Hydra time; missing -> `InterpolationKeyError` even if you never run RF3 | G:82-83 | remove the `rf3folding` block instead of faking paths |
| env `USE_V2_COMPLEXA_ARCH` | unset (v1) | chooses `local_latents_transformer` vs `_v2` at import time (`proteina.py:26-35`) | | leave unset for ligand (7.3) |
| env `ESM_DIR`, `HF_HUB_OFFLINE`, `PYTHON_EXEC` | | local ESM cache; offline mode; python used to call LigandMPNN (`inverse_folding_models.py:268`) | | set `PYTHON_EXEC` to env python |
| **cwd rule** | | LigandMPNN is called as `./community_models/LigandMPNN/run.py` with model params under `./community_models/LigandMPNN/model_params/` (`inverse_folding_models.py:273-282`); outputs go to `./inference` | | run from the repo root, or symlink `community_models`, `configs`, `assets`, `ckpts` into the run folder |

Not exposed as options at this SHA: amino-acid composition control during generation (no omit/bias/logit-bias in `generate`, `proteina.py`, `flow_matching/`, `partial_autoencoder/`; grep-verified), glycan/ligand pose update between search steps, ligand pose templating in the reward.

---

## 3. Install requirements for a manual Python 3.12 conda env (no uv, no Docker, glibc 2.31)

Source of truth: `env/build_uv_env.sh:1-221`, `env/constraints.txt:1-4`, `pyproject.toml:1-60`, `env/smoke_test.py`. PyPI wheel tags were queried on 2026-11-26 (PyPI JSON API); they are the latest releases that satisfy the pin ranges and may drift (`pandas>=2.3.0` resolves to 3.x today; `transformers>=5.3.0` to 5.24.x). Nothing was installed.

### 3.1 What `build_uv_env.sh` does (7 steps), and the pip equivalent

1. Install uv (`curl ... | sh`): we skip; use `pip` inside the conda env.
2. `uv venv --python 3.12`: `conda create -p <DATA_ROOT>/miniforge3/envs/complexa python=3.12` (Python must be exactly 3.12: `requires-python >=3.12`; the script refuses other versions, `build_uv_env.sh:48-51`).
3. `uv pip install --constraint env/constraints.txt torch==2.7.0+cu126 --index-url https://download.pytorch.org/whl/cu126` -> same with pip (`--index-url` for this one command; the pytorch index is fast from the server).
4. `uv pip install --constraint env/constraints.txt --index-strategy unsafe-best-match -e <repo>` -> `pip install -c env/constraints.txt -e . --extra-index-url https://download.pytorch.org/whl/cu126` (pip ignores `[tool.uv] extra-index-url` at `pyproject.toml:78-80`; plain pip already takes the best version across indexes). Editable build uses hatchling; the wheel config also exposes `community_models/{openfold,colabdesign,ProteinMPNN,LigandMPNN}` as top-level packages (`pyproject.toml:85-100`), so the vendored `colabdesign` shadows PyPI's.
5. `uv pip install torch_scatter --only-binary=:all: -f https://data.pyg.org/whl/torch-2.7.0+cu126.html` -> the wheel there is `torch_scatter-2.1.2+pt27cu126-cp312-cp312-linux_x86_64.whl` (plain `linux_x86_64` tag, so pip will not refuse it for glibc, but whether it loads on glibc 2.31 is untested; fallbacks: build from source with nvcc, or a pure-torch `scatter_mean` shim, because only `nn/feature_factory/seq_cond_feats.py` and `nn/old_feature_factory.py` import it). `data.pyg.org` reachability from the server is unknown.
6. (full install only) `[data-prep]` (modin[ray]), `colabdesign==1.1.1 alphafold-colabfold==2.3.7 jax[cuda12]==0.4.29 jaxlib==0.4.29+cuda12.cudnn91 flax==0.9.0 rc-foundry[all]`, vendored colabdesign, tmol from git commit `d8a6f7f9649d36e74440bca25246ee7c467ce490`. **Skip all of this** for the ligand workflow: JAX/colabdesign are imported lazily only by the AF2 reward, ColabDesign eval and sequence hallucination (`rewards/alphafold2_reward*.py`, `binder_metrics.py:262`, `search/sequence_hallucination.py`); tmol only by `rewards/tmol_reward.py` and `binder_eval.py:49`; `rc-foundry` is the RF3 CLI and no source file imports `foundry`/`rf3` (grep-verified). tmol compiles CUDA extensions (needs nvcc, not verified on `work`). The README confirms the minimal path: `--minimal` "keeps PyTorch, the matching prebuilt torch-scatter wheel, Graphein, and Atomworks ML/OpenBabel support (including ligand processing)".
7. `uv pip check`, then `graphein==1.7.7 --no-deps` (only `graphein.protein.resi_atoms` and `graphein.utils.dependencies` are used, `utils/constants.py`, `utils/cluster_utils.py`; its own dependency `bioservices` is deliberately omitted).

### 3.2 Dependency list and glibc/wheel status

| Package (pin) | Needed for our route? | cp312 x86_64 wheel / glibc tag (PyPI, 2026-11-26) |
|---|---|---|
| python | 3.12 | n/a |
| torch `2.7.0+cu126` (constraint `env/constraints.txt:2`) | yes | official wheel, manylinux_2_28 (not re-queried; torch 2.7.0 wheel tag) -> OK on 2.31; pulls pinned nvidia-cu12 wheels, e.g. `nvidia-cudnn-cu12==9.5.1.17` (manylinux_2_28). Driver 570 / CUDA 12.8 >= cu126 |
| torch_scatter 2.1.2+pt27cu126 | yes | `linux_x86_64` from data.pyg.org, load test needed |
| lightning `>=2.5.0,<2.6` (comment: "2.6.1 caused loading weight issue", `pyproject.toml:23`) | yes | pure Python (2.5.6 latest in range) |
| hydra-core `==1.3.1`, omegaconf (<2.4 via hydra), antlr4-python3-runtime 4.9.x | yes | pure/sdist |
| transformers `>=5.3.0` (`pyproject.toml:28`; resolves 5.24.1, needs huggingface-hub>=1.31, tokenizers>=0.23, safetensors>=0.8) | only for ESM/ESMFold eval | pure + abi3 manylinux_2_17 wheels |
| atomworks `[ml,openbabel]==3.0.4` (requires biotite==1.6.0, rdkit>=2024.3.5, pyarrow>=23.0.1, pillow>=12.3.0, cytoolz, cython, scipy; `[ml]`: numba, einops, beartype, filelock; `[openbabel]`: openbabel-wheel>=3.1.1.22) | yes (ligand loading, AF3 feature encoding) | pure wheel; biotite 1.6.0 manylinux_2_24/2_28; rdkit manylinux_2_28; pyarrow manylinux_2_28; pillow manylinux_2_27/2_28; numba/llvmlite manylinux_2_27/2_28; openbabel-wheel manylinux_2_17 -> all OK on 2.31 |
| biotite `==1.6.0` (needs biotraj>=1.0,<2) | yes | biotraj manylinux_2_17 |
| numpy `>=1.23.5,<2` | yes | 1.26.4 manylinux_2_17 |
| scipy `>=1.13.1,<2`, pandas `>=2.3.0` (unbounded above: gets 3.x), scikit-learn, h5py, xarray, deepdiff `>=8.6.1`, plotly, seaborn, einops `>=0.7,<1`, jaxtyping, loralib, ml-collections 0.1.1 (sdist), multipledispatch, pydantic, rich 14.0.0, rich-click, loguru 0.7.2, tqdm 4.66.4, joblib 1.4.2, wget 3.2 (sdist), dm-tree 0.1.8, python-dotenv `>=1.2.2,<2` | yes | manylinux_2_17 ... 2_28 wheels or pure; OK |
| biopandas 0.5.1, biopython, cpdb-protein 0.2.0 (sdist, pure), graphein 1.7.7 (`--no-deps`) | yes | pure / manylinux2014 |
| **ProDy `==2.6.1`** (`pyproject.toml:49`, comment "error with 2.4.1") | **no: not imported anywhere in `src/` or `script_utils/` (grep-verified for `import prody`/`from prody`)** | **cp312 wheel is `manylinux_2_35` only** -> on glibc 2.31 pip falls back to the sdist and needs a C compiler. This is the glibc blocker I could confirm. Install the project with ProDy excluded (`pip install --no-deps -e .` plus the explicit list above), or let it compile. |
| mdtraj `==1.10.2` | no (only `datasets/filters.py` and data-prep scripts) | manylinux_2_17 wheel; requires netCDF4 (abi3 manylinux_2_28) |
| wandb `==0.23.1` | no (training only) | `py3-none-manylinux_2_28_x86_64` |
| modin[ray] (`[data-prep]`) | no | skip |
| jax 0.4.29, jaxlib 0.4.29+cuda12.cudnn91 (manylinux2014 wheel on the JAX release page), flax 0.9.0, dm-haiku 0.0.12 (`constraints.txt:4`), colabdesign 1.1.1, alphafold-colabfold 2.3.7 | no (AF2 only) | OK on 2.31 if ever needed |
| rc-foundry (RF3) | no (we use AF3). Note: rc-foundry 1.0.0 (2026-11-25) needs torch>=2.11, incompatible with the torch 2.7.0 pin; 0.1.12 (2026-03-09) accepts torch>=2.2 | n/a |
| tmol (git `d8a6f7f9...`) | no (not supported for ligands) | source build with CUDA |
| external binaries `dssp`, `sc` (README: take from FreeBindCraft `functions/`), foldseek, mmseqs | no | built elsewhere; glibc unknown |

`env/smoke_test.py` (`--minimal --cuda`) asserts `torch.__version__ == "2.7.0+cu126"`, a `scatter_mean` forward/backward on GPU, and imports `proteinfoundation.generate`, `...datasets.pipelines.complexa_ligand`, `...search.search_factory`. Note it imports `proteinfoundation.datasets.pipelines.complexa_ligand`, which I did not read.

### 3.3 Reproducibility
Unpinned ranges (`pandas>=2.3.0`, `transformers>=5.3.0`, `scipy`, `pydantic`, `omegaconf`, ...) resolve to newer versions than NVIDIA's tested set. `[SUGGESTION]` after the first successful smoke test, save `pip freeze` to `<DATA_ROOT>/pd/tools/Proteina-Complexa/env_freeze_<date>.txt` and `docs/tools.md`, and reinstall from it.

### 3.4 Weights (HF blocked; mirror works)
`[SUGGESTION]` do not use `complexa download` (wget from `api.ngc.nvidia.com`, `env/download_startup.sh:296-317`). Fetch both files by hand, from HF via the mirror: `https://hf-mirror.com/nvidia/NV-Proteina-Complexa-Ligand-Target-160M-v1/resolve/main/complexa_ligand.ckpt` and `.../complexa_ligand_ae.ckpt` (I could not test the mirror from here; resumable `curl -C -`), then `sha256sum` against the values in the header. Total 5.9 GB. LigandMPNN weights: `bash community_models/LigandMPNN/get_model_params.sh ./model_params` (wget from `files.ipd.uw.edu`; needs `ligandmpnn_v_32_010_25.pt` for the hard-coded call; reuse the copy from the existing LigandMPNN install if present, see `docs/tool_dossiers/ligandmpnn_options_used.md`). ESM2/ESMFold only if the monomer/ESM metrics are kept (HF mirror). Weights go to `<DATA_ROOT>/pd/weights/`, code to `<DATA_ROOT>/pd/tools/Proteina-Complexa` (cloned on the Mac and synced by `scripts/sync_to_server.sh`, since the server has no GitHub access of its own; GitHub downloads are slow).

---

## 4. Paper-level workflow, benchmarks and caveats

*Read: arXiv 2603.27950 v1 full HTML text (main + all appendices, ~180k characters, section numbers cited) and bioRxiv/PMC13596280 main text and Methods (full). The wet-lab Supplement (Figures S1-S9, Tables S1-S6) could not be retrieved (PMC and bioRxiv return a bot-check page) and was NOT read.*

**Model and training (arXiv Sec. 3, App. G, Table 14).** Separate protein-target and ligand-target models. Ligand model: VAE pretrained on AFDB monomers up to length 512 (140k steps, 32 A100); flow model pretrained on AFDB (270k steps, 48 A100); third stage LoRA (rank 32, alpha 64) on PLINDER complexes plus AFDB monomers, spatial crop to 512 tokens (binder residues + ligand heavy atoms), 60k steps, 96 A100, ligand features masked 50% of the time (App. G.3, Table 14 "target dropout 50%"). PLINDER curation excluded ions/single atoms and buffer artifacts; the text states "excluding biologically relevant cofactors and sugars" from the artifact list, so sugars appear to be retained (App. D, the sentence is ambiguous). The released HF/repo model card says ~80,000 PLINDER structures (`assets/model_card/overview.md:123`).

**Inference (arXiv Sec. 3.4, App. H; wet-lab Methods "Inference-time search").** Best-of-N, beam search (N=4, L=4, K=100), Feynman-Kac steering (beta=10), MCTS; rollouts are completed, decoded, folded and scored at every K steps. 400 sampling steps, eta_x=eta_z=0.1 (App. G.4). Ligand reward in all arXiv ligand scaling experiments = 0-1 normalised RF3 min ipAE (App. I.7).

**In-silico success for ligands (arXiv Sec. 3.3 / App. F):** `min_ipAE < 2` and binder C-alpha scRMSD < 2 A and ligand scRMSD (after aligning on the binder) < 5 A, each over RF3 refolds of self, LigandMPNN and fixed-interface MPNN sequences. Model card Table (four small molecules, 200 samples of length 100 each, no search): Complexa unique successes SAM 10, OQO 6, FAD 17, IAI 19 vs RFdiffusion-AllAtom 2, 3, 5, 8 (`assets/model_card/overview.md:153-159`; arXiv Table 1). That is <= 10% absolute success for drug-like ligands. App. I.7: "despite passing min ipAE and binder backbone scRMSD, the majority of samples fail due to having a ligand scRMSD >= 5"; the authors say their reward does not capture binding-site specificity.

**Carbohydrate campaign (bioRxiv Results "De novo carbohydrate-antigen binders" and Methods "Carbohydrate binders"):**
1. Conditioned the ligand model on the **type II A pentasaccharide** (a free pentasaccharide, not a glycoprotein glycan).
2. Rewards: pocket burial + Tmol hydrogen-bond energies + RF3 interface confidence. After every search step RF3 (run "without ligand templating") predicted the bound complex and "its predicted bound sugar conformation was fed back as the ligand pose for the next step so that binder generation and glycan conformation co-evolved." The search algorithm, N, replicas and reward weights are not stated in the main text.
3. 23 designs (<10 kDa) expressed in E. coli. Fluorescence polarization (iFluor488-labelled pentasaccharide): 15 of 23 exceeded +10 mP over tracer-only; competition with excess unlabelled sugar returned the signal to baseline; BLI with immobilised glycan showed on-rate and very slow off-rate. KD from FP titration: five well-constrained values ~12-340 uM; the five shown designs 10.1-814.3 uM (design 3 is an extrapolated estimate).
4. Blood-typing: His-tagged designs on Ni-NTA beads (multivalent). Design 3 agglutinated type A2 but not type B cells; designs 1, 9, 11, 15, 19 agglutinated A and/or B without preference. Design 15 was shown to bind a shared feature (L-fucose competition at 250 uM; predicted fucose stacking). Design 3 placed a Tyr to hydrogen-bond the A-specific N-acetyl group (model-based rationale only).
5. Caveats the paper itself states: weak affinities (tens to hundreds of uM, comparable to natural lectins), multivalency was needed for the cell assay, fucose off-target binding "compresses the dynamic range", screening was in a single format (no glycoprotein-bound glycan, no branched N-glycan, no sialylated or antennary fork).

**Other reported numbers useful for planning (bioRxiv):** protein campaigns used beam search + AF2 interface-pAE reward, 1,500 candidates per hotspot set, hit rates 63.5% (PDGFR) and 10.4% (PD-L1) by SPR; 1,015,870 sequences on 127 targets by phage display, codesigned sequences gave a 1.87% specific hit rate vs 1.13% for ProteinMPNN redesign on the same backbones; >140,000 GPU hours for the benchmark; monomer expression 41/48. These are protein-target numbers and say nothing about glycan success rates.

---

## 5. Repo-vs-paper (and repo-vs-docs) discrepancies

| Topic | Paper / docs state | Repo does at `618a5a0` | Impact for us |
|---|---|---|---|
| Ligand pose feedback | bioRxiv Methods: RF3-predicted sugar conformation replaces the ligand pose before the next generative step | Not implemented. `LigandFeatures` builds tensors once in `setup` (`gen_dataset.py:656-691`) and replicates them per length; the reward path rebuilds the temp PDB from the original `model.ligand` (`reward_utils.py:106-113`, `generate.py:646-648`) | The published glycan loop cannot be reproduced without our own code (modify `x_target`/`ligand` between search steps, or generate against an ensemble of fixed conformers). |
| Pocket-burial reward | used for carbohydrates | no reward class for it (`rewards/` has only AF2, RF3, Tmol, bioinformatics) | custom reward needed |
| Tmol H-bond reward for ligands | used for carbohydrates | README: "TMOL reward not supported for ligand binder / AME pipelines"; commented out (G:101-109) | not available |
| RF3 reward conditions | "RF3 run without ligand templating" | matches in the reward path (no templating kwargs); evaluation passes `ground_truth_conformer_selection=[A]` (`utils/rf3_model.py:124-128`) | evaluation conformer is the input conformer, not predicted |
| Ligand eval sequences | MPNN + MPNN-FI (6 A interface) + self (App. F) | config default `sequence_types: [self, mpnn]`, `interface_cutoff: 8.0`, 2 redesigns | set explicitly |
| Ligand success thresholds | min ipAE<2, binder<2 A, ligand<5 A | same (`binder_analysis_utils.py:97-116`) | RF3-calibrated; AF3 needs recalibration |
| Sampling temperature | wet-lab paper varies "sampling temperature" | config exposes `sc_scale_noise` etc. (S:33, 52); no field called temperature in sampling (the `temperature: 0.1` in G:64 belongs to FK steering) | mapping inferred, ask authors/test |
| Folding backends | docs list `boltz2_default`, `esmfold` for `binder_folding_method` (E:23, overrides.md) | only `colabdesign` and `*rf3*` are accepted (`binder_eval.py:96-116`) | adding AF3 means editing `initialize_folding_model` and `run_binder_eval` |
| Parallel jobs | README: "if you have multiple GPUs, increase gen_njobs" | job i gets `CUDA_VISIBLE_DEVICES=i` (`cli_runner.py:719`) | single GPU: own launcher |
| `gen_njobs`/`eval_njobs` default | skills `overrides.md` says 2 | YAML says 1 (P:40-41) | YAML wins |
| `delete_non_top_n_samples` | CONFIGURATION_GUIDE example shows false | ligand YAML sets true (G:146) | silent deletion risk |
| `USE_V2_COMPLEXA_ARCH` for ligand | comment `proteina.py:26`: "use v2 (ligand / AME models)" | skills `pipelines.md:124-126`: ligand = v1 (unset), AME = v2; ligand YAML sets no `env_vars` | verify at model load (7.3) |
| Target dict | `skills/complexa-target/.../target_schema.md:253` says `ligand_targets_dict.yaml` contains `Cambridge_bloodsugar_A_4D71_pdb` | the shipped dict has only 4 entries (T:1-48); `git grep Cambridge` finds only the skill doc | the carbohydrate target and its settings are not released |
| Seeds | n/a | LigandMPNN `--seed` never applied (`inverse_folding_models.py:291-297`); generate seed = `seed+job_id` | MPNN redesigns not reproducible |
| Amino-acid restriction | MPNN omits only Cys in eval (`binder_metrics.py:190,236`) | no restriction in generation | project rule 0 Cys/0 Pro not met by default |
| Success reporting | paper states ligand RMSD failure dominates | reward uses only min ipAE (G:85-99) | add ligand-RMSD-aware filtering ourselves |
| Model card | "ten checkpoints, seven latent diffusion models and three autoencoders" (HF card line 93) | lists three flow models + three AEs | cosmetic |

---

## 6. What we should use `[SUGGESTION]`

1. **Role:** candidate generator for 3-5 sugar targets (LacNAc-Man and the 5-sugar triantennary fork). Treat outputs as candidates, never as validated binders: the only glycan evidence is one free pentasaccharide, KD tens-hundreds of uM, 15/23 FP hits above a 10 mP cut, and avidity (bead multivalency) was needed to see discrimination.
2. **Target preparation (our own file, public structures only):** one PDB/CIF, ligand on chain A, heavy atoms only (no explicit H, the code does not strip them), CCD residue and atom names (the model sees atom-name characters), all residues of the glycan in one file with inter-residue bonds present so `ligand.bonds` is complete, coordinates centered (the `_centered` naming in the shipped files; the generator re-centers `x_target`, but the reward path writes the original `ligand` coordinates, `reward_utils.py:106-113`). `ligand_only: True`, `use_bonds_from_file: True`, `SMILES: null`, `binder_length: [40, 88]`.
3. **Stages:** (a) `complexa validate design` and the 4 shipped ligand targets as a smoke test (see 6.6); (b) dry run on one glycan: `search.algorithm=single-pass`, `reward_model=null`, `dataloader.dataset.nres.nsamples=4`, check that the ligand tensors have the expected bond count, that sequences are not degenerate, and measure GPU memory/time at batch 4-16; (c) production: `best-of-n` with our AF3 reward (min ipAE as in the repo reward), `nsteps=400`, `filter.delete_non_top_n_samples=false`; beam search only if the AF3 oracle is fast enough (cost = number of lookahead samples N*W*B*S per input).
4. **Oracle swap:** write `AF3RewardRunner(BaseRewardModel)` in a new module referenced by `_target_` (interface: `score(pdb_path, requires_grad=False, **kwargs)` returning `standardize_reward(reward=<components>, total_reward=<tensor>, ...)`, class flags `IS_FOLDING_MODEL=True`, `SUPPORTS_GRAD=False`, `SUPPORTS_SAVE_PDB=False`, `base_reward.py:56-120`; keep the metric names the RF3 runner emits so downstream CSV code works). Input is a temp PDB with binder chain B and ligand chain A (`reward_utils.py:106-113`); the ligand must be passed to AF3 as the right glycan/CCD entity, not as a SMILES-only ligand if branches matter. Scoring is serial per sample (`reward_utils.py:134-160`): plan batching or a daemon. For evaluation add an `AF3` branch to `initialize_folding_model` (`binder_eval.py:96-116`) and `run_binder_eval` (`binder_metrics.py:262-300`), or score Complexa's `top_samples` PDBs with our own script.
5. **Project rule 0 Cys / 0 Pro:** (i) generation has no control, so (ii) add a hard post-filter on `aatype`/sequence, and (iii) optionally a custom reward model that returns a large negative term for any C or P (added via `CompositeRewardModel` weights) so beam search prunes them; (iv) for MPNN arms call LigandMPNN ourselves with `--omit_AA "CP"` (the vendored `run.py` flag is `--omit_AA`, `run.py:788`; `--bias_AA "C:-100,P:-100"` also exists, `:769`) because the repo hard-codes `["C"]`. Our scoring script must hard-fail any binder with C or P and report the count.
6. **2-minute-class smoke test (for `Neon`, only after human approval, nothing run yet):** after the install and weights, `cd` to the run folder, `complexa validate design <our P copy>`, then `complexa generate <P copy> ++generation.task_name=41_7BKC_LIGAND ++generation.search.algorithm=single-pass ++generation.dataloader.dataset.nres.nsamples=2 ++generation.args.nsteps=100 ++generation.reward_model=null ++gen_njobs=1` (all keys exist in section 2). Expect 2 sample folders with a binder PDB and a complex PDB each, no CUDA OOM, and a reward CSV of NaN/zero rewards. Check `nvidia-smi` first and use `taskset -c 0-47,96-143`.
7. **Parallelism:** one generate process per job via our launcher (not `gen_njobs>1` in the CLI), measure GPU occupancy first as the project rule requires; a Proteina forward at batch 16 is the unit to profile (no published A100 numbers; `skills/.../hardware.md` lists 32 GB min / 48 GB recommended for the ligand pipeline, marked "(empirical)" there, i.e. not measured by the authors in the docs).

---

## 7. Open questions for the human check

1. **Licence:** confirm NVIDIA Open Model License use inside the company (indemnity clause 8, guardrail clause 2.1, unilateral update clause), and which text applies (HF card links the June 2024 agreement, the repo carries April 2025). Separately confirm AF3 weight terms on `/opt/soft`, which this dossier did not assess.
2. **Eval/oracle patching scope:** do we patch the repo (AF3 branch, `omit_AAs` `CP`, seed bug) or keep the repo untouched and score with our own scripts only? Recommendation: untouched repo for generation, own scripts for scoring.
3. **`USE_V2_COMPLEXA_ARCH` for the ligand checkpoint:** code comment says v2, skill docs say v1. Decide by a load test (a shape mismatch/KeyError at model load answers it); do not override without a test.
4. **Glycan target file:** how are glycosidic bonds delivered (PDB CONECT, CIF `_struct_conn`/`chem_comp_bond`, or atomworks inference)? Dry run must print the bond count of `ligand.bonds` and compare with the expected heavy-atom graph; if SMILES is used, atom order must match the file exactly (the code only warns on mismatch, `gen_dataset.py:753-765`). Which CCD naming for sialic/fucose/GlcNAc residues (the model sees atom-name characters).
5. **Rigid vs flexible glycan:** the generator takes one fixed conformer. Options: reimplement the paper's pose feedback, or run one task per conformer from a public ensemble (GlycoShape-type, see `docs/tool_dossiers/reglyco_glycoshape.md`), or accept rigid input. Which one?
6. **Success definition:** `min_ipAE*31<2 A`, binder RMSD <2 A, ligand RMSD <5 A are RF3/drug-like thresholds; the paper's own ligand failures were dominated by ligand RMSD. Who sets the AF3 thresholds and the glycan-specific criteria (H-bonds to each hydroxyl, burial)? Also whether a "binder" that fits the free pentasaccharide is relevant for glycans on the 3-5 sugar targets in context (the paper tested only free sugar).
7. **Search budget:** AF3 as a reward is far slower than RF3 per sample; accept best-of-N only, or invest in a batched/daemon AF3 scorer for beam search?
8. **Dependency drift:** accept `pandas>=2.3` resolving to 3.x and `transformers` 5.x (the authors tested unknown versions), or pin to an earlier snapshot? ProDy: skip (unused) or compile?
9. **Sampling temperature:** the wet-lab paper varies it; confirm with the repo/authors that it is `sc_scale_noise` (S:33, 52) before using it as a diversity lever.
10. **Supplement:** the bioRxiv Supplement (carbohydrate reward weights, search settings, per-design metrics, Table S1-S6) is the missing evidence; the human may supply the PDF (public document, no company data involved).
11. **VRAM/throughput:** no measured A100 numbers for the ligand model at our batch sizes; measure in the dry run before planning concurrency (and check `nvidia-smi` for other users' processes first).

---

## 8. Provenance: READ vs NOT read

- **READ (full unless stated), repo @ `618a5a0`:** `README.md` (full), `LICENSE`, `licenses/license_{code,weights,third_party,datasets}.txt` (headers/key clauses; weights agreement fully), `pyproject.toml`, `env/{build_uv_env.sh,constraints.txt,.env_example}`, `env/download_startup.sh` (download functions and flags), `env/smoke_test.py` (first 80 lines), `env/docker/Dockerfile` (grep of FROM/apt/ENV), `docs/INFERENCE.md`, `docs/CONFIGURATION_GUIDE.md` (full), `docs/EVALUATION_METRICS.md` (headings + ligand sections + thresholds), `assets/model_card/overview.md` (full), `assets/model_card/safety.md` (head), `assets/target_data/README.md`, the five ligand pipeline YAMLs, `configs/pipeline/{base_gen_data,model_sampling}.yaml`, `configs/targets/ligand_targets_dict.yaml`, `configs/nn/local_latents_score_nn_160M_ligand_chainbreak.yaml` (first 55 lines), `skills/complexa-design/references/{pipelines,overrides,troubleshooting(first 150 lines),hardware(first 54 lines)}.md`, `skills/complexa-target/references/target_schema.md` (head and example 3). Source: `generate.py` (full), `filter.py` (full), `proteina.py:15-60, 555-762`, `cli/cli_runner.py:570-735, 800-1325, 2005-2048`, `datasets/gen_dataset.py:15-150, 604-925`, `rewards/base_reward.py:1-200`, `reward_utils.py` (full), `rf3_reward.py:1-460, 759-790`, `rewards/README.md` (first 80 lines), `search/{best_of_n_search,single_pass_generation,search_factory}.py` (full), `search/beam_search.py:1-140`, `metrics/binder_metrics.py:100-330`, `metrics/inverse_folding_models.py:225-310`, `evaluation/binder_eval.py:70-330`, `utils/rf3_model.py:1-140`, `utils/pdb_utils.py:490-516`, `flow_matching/rdn_flow_matcher.py:332-390` (partial), `datasets/atomworks_ligand_transforms.py:96-136, 485-520`, `datasets/transforms.py:3275-3340`, `result_analysis/binder_analysis_utils.py:97-116`, grep-based checks of imports and `omit/bias` terms across `src/` and `script_utils/`.
- **READ, paper:** arXiv 2603.27950 v1 HTML text (all sections, appendices E, F, G, H (partly), I.6-I.7, I.12, Table 14); PMC13596280 JATS full text (Introduction, Results 2-9, Methods incl. Carbohydrate binders, declarations, code availability). HF model card README and API metadata for the ligand checkpoint.
- **NOT read:** the bioRxiv Supplement PDF (S1-S9, Tables S1-S6; blocked), the figure images of both papers, arXiv App. A-D (La-Proteina background), App. H algorithm pseudo-code beyond the search description, App. J-L, the AME enzyme sections (I.8+), Teddymer details; in the repo: `nn/*` model code, `partial_autoencoder/*`, `flow_matching/*` beyond the sampler switch, `datasets/pipelines/*`, `datasets/transforms.py` beyond the centering transform, training configs and `docs/TRAINING.md`, `docs/SWEEP.md`, `docs/SEARCH_METADATA.md`, `configs/sweeps/*`, `script_utils/*` except the two download scripts' headers, `cli/validate.py` and `cli/target_manager.py` bodies, `metrics/ipsae.py`, `rewards/{alphafold2,tmol,bioinformatics}_reward.py` bodies, `search/{fk_steering,mcts_search,sequence_hallucination}.py` bodies, `evaluation/{monomer,motif}*_eval.py`, `analyze.py` (3235 lines; only default thresholds located), `evaluate.py` (only config-key reads grepped), the 3 non-ligand pipelines, `community_models/*` (only `LigandMPNN/run.py` flag definitions grepped), the other 5 skills' references, `env/docker/*` beyond grep.
- **Not verified:** the hf-mirror route and NGC API reachability from `work`; torch_scatter wheel loading on glibc 2.31; the glibc tag of the official torch 2.7.0+cu126 wheel (stated from knowledge of the PyTorch manylinux_2_28 builds, not re-queried); whether `rc-foundry` is needed by any code path I did not read; the PyPI-resolved versions of unpinned packages (will change daily). Nothing was installed or run; no company data (no target sequences or internal files) was used or sent anywhere.
- **Reminder for Hydrogen/Main:** add a pointer to this dossier in `docs/tools.md` after the human check.
