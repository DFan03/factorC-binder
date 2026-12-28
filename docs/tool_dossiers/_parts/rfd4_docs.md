# RFD4-Proteina: docs + skills part (Sonnet reader; suggestions only, human checks)

**Status: all scoped docs and skills read in full at commit bc004fe (the installed version). Items below not in the main dossier; contradictions in section 4. All [SUGGESTION] items need human decision.**

Line numbers = lines of the file at bc004fe (raw.githubusercontent.com). "undocumented" = not stated in the scoped files.

## 1. Files read (all at bc004fe61811225b83ef5a815963dfed47dd3639)
AGENTS.md; docs/contributing/developer-guide.md; docs/how-to/input_prep/python-api.md; docs/how-to/advanced/{backends,custom-metrics,foldseek,metric-guidance,multi-job-runs,offline-metrics,pre-oracle-transforms}.md; docs/concepts/{annotated-cif,metric-guidance,metrics,partial-diffusion,refolding,search}.md; docs/concepts/workflow.rst (text labels and toctree only; the rest is SVG); docs/how-to/{search,partial-diffusion,read-outputs,cookbook}.md; docs/reference/{checkpoints,output-format}.md; skills/rfd4-proteina-{annotated-cif,autoresearch,campaign,commitment-curves,evaluate,generate,package,search,setup}/SKILL.md; plus the task reference skills/.../pb.md (protein binder). The mapping "developer-guide.md" = docs/contributing/, "python-api.md" = docs/how-to/input_prep/.
Also checked via GitHub compare API: origin/main 6306a21 is 25 commits ahead; changed docs/skills files: docs/how-to/binder-in-10-lines.md, docs/installation.rst, docs/quickstart.rst, docs/conf.py, tutorial notebooks, skills/rfd4-proteina-search/references/rewards.md (6 lines). No scoped concept/how-to/reference file changed. Changes not read.

## 2. Options/keys/flags not in the main dossier (name | default | meaning | file:line)

### docs/how-to/search.md and concepts/search.md (reward-guided beam search)
| key | default | meaning | where |
|---|---|---|---|
| `search.checkpoints[]` (flat block) | none | each checkpoint lists its own `metrics`, `rewards`, scoring source | how-to/search.md:16-51 |
| `search.n_branch` | see file | children per surviving beam per interval; per-checkpoint value overrides | search.md:61-63, :215 |
| `search.beam_width` | see file | beams kept per checkpoint | search.md:63 |
| `search.reward` | n/a | clipped combined reward; criteria may read it | search.md:56, :101, :137-141 |
| `use_clean_prediction` | undocumented default here | score the clean-prediction instead of noisy state; BioIR rejects it | search.md:101-110; backends.md:26 |
| `continuation_criteria` | none | filter what continues; BioIR rejects | search.md:137-141; backends.md:26 |
| `search.save_rollouts`, `search.save_criteria` | off | save scoring rollouts, also losing candidates | search.md:89 |
| `save_states`, `resume_from`, `resume_seed` | off | save intermediate states; resume only the saved batch, new output dir for another continuation | search.md:195-215 |
| `FoldseekNoveltyMetric` (`tm_threshold`, `min_coverage`, `threads`, `timeout`, env `FOLDSEEK_EXEC`) | n/a | novelty as checkpoint metric; threshold `is_novel`; tag `search_novelty` keeps it out of final eval | search.md:150-186 |
| `archive_dir` on a final `PassCriterionMetric` | none | publishes passing designed chain to an archive | search.md:188 |
| `inference_experiment=sm_binder_hbond_search`, `inference_beam_example` | n/a | shipped search examples (structure-only / oracle reward) | concepts/search.md:61-66 |
Binder relevance [SUGGESTION]: search is optional; skip for the first dry run, consider later with rewards = refold ipAE / hotspot terms only after the plain pipeline works.

### docs/how-to/partial-diffusion.md, concepts/partial-diffusion.md
| key | default | meaning | where |
|---|---|---|---|
| `generation.args.partial_trajectory_fraction_steps` | off | run this fraction of `nsteps`, rounded, min one step; nsteps unchanged | how-to/partial-diffusion.md:14-19 |
| `generation.args.partial_t_backbone`, `partial_t_latent` | off | separate noise level for backbone and sequence/sidechain latents | :23-25 |
| `generation.args.couple_partial_t` | false | derive one t from the other | :25 |
| `generation=inverse_folding` | off | keep backbone, design sequence/sidechains | :43-44 |
| `generation.model.local_latents.simulation_step_params.tsr_k` | 4 | lower k raises temperature | :46 |
| `...tsr_sigma` | 12 | secondary temperature control | :47 |
Binder relevance: partial diffusion of an existing binder (for example a passing design) at low t = local redesign; requires the binder atoms in the input CIF (undocumented whether the target stays fixed; the annotated CIF decides).

### docs/reference/output-format.md
| name | default | meaning | where |
|---|---|---|---|
| `save_chain_of_interest` | false | also write binder-only CIF; needed for foldseek clustering | :48, :116-117 |
| `generation.args.save_trajectory_every` | 0 | write `trajectories/` | :49 |
| `compress_outputs` | gen/eval plain `.cif`; training validation `.cif.zst` | override compression | :87-94 |
| `aggregate_metrics --cleanup_chains=false`, `--output_dir`, `--foldseek_threads` | n/a | aggregation flags; writes `aggregated_metrics.csv`, `per_task_metrics.csv` | :54, :111-120 |
| `skip_existing` | undocumented | resume | :93-94 |
| Standard annotations SA_SRC, SA_CRDSRC, SA_IDXGRPSRC, SA_CWI, SA_UII | written to every output CIF | provenance per atom | :184-205 |
Output dirs: `inference_metrics/` (generate with `metrics_tags`), `evaluation_metrics/` (evaluate), each with `per_example_metrics.csv` (:37-39). Hydra config dir is `./hydra_outputs` not `out_dir`; per-design manifest = CSV rows embedding resolved `generation.*`, `ckpt_path`, `ckpt_name`, `seed` (:58-60). Column naming: `<metric_key>.<output>`, e.g. `oracle_ppi.min_ipae_coi`, `ppi.pass` (:100-101). Refold files: `{example_id}_{save_id}_{oracle_name}_refolded.cif` (:74).
Refold addresses (:126-176): `refold.apo`, `refold.untransformed` (only if exactly one such refold), `refold.oracle_ppi`, `refold.{oracle_config_key}.{save_id}`; two addresses in `input_kwarg_names` turn a StructureComparisonMetric into a cross-comparison; tags `is_refold:`/`exists_refold:` are auto and never set in `metrics_tags`.

### docs/how-to/advanced/
- backends.md:3-58: `inference_backend=native|bioir` (default native); `bioir.cuda_graph` true, `bioir.cuda_graph_max_tokens` 511, `bioir.max_graphs` null (two), `bioir.attention_backend` null, `bioir.match_reference_rng` false (:41-45). BioIR beam search rejects `use_clean_prediction`, `continuation_criteria`, per-checkpoint `n_branch`, `save_states`, `resume_from` (:26); no guidance, trajectory export, non-beam search (:58); results not bitwise equal to native (:27-28). [SUGGESTION] stay on native.
- pre-oracle-transforms.md:4-34: `OffTargetSubstitutionTransform` with `off_target_paths` (one refold per entry, specificity assay as `oracle_off_target`); substitutes target atoms, flags `is_loaded_target`; reuses stale results under same `output_dir`/`save_id` (:28-29). Relevant to our design goal (binder must not bind the glycosylated state): could be used for off-target checks, but covalent bonds to glycans are not handled (:21-25, see section 3).
- custom-metrics.md:149-158, :281-308, :388-399: `PassCriterionMetric` with `min_of/max_of/mean_of`, `frac_under_thresholds`, `aggregation` lists; `AtomPairDistanceMetric`; `input_kwarg_names`; key naming `min_ipae_<A>_<B>`.
- metric-guidance.md (how-to) and concepts: guidance must be differentiable, only `ContractCAMetric` shipped, full generation only; shipped example is a mechanics test (concepts:61-66). [SUGGESTION] keep off (matches main dossier).
- foldseek.md (14 lines): cluster using `chain_of_interest`; offline-metrics.md: run metrics offline via `rfd4-evaluate`; multi-job-runs.md: `launch_generate.sh` + auto `aggregate_metrics`.

### docs/how-to/input_prep/python-api.md
Python API for building condition specs and writing annotated CIFs: :49-72, :116-124, :158-161 (details of function names are in the file; not duplicated here to avoid copy errors).

### docs/reference/checkpoints.md
Roles: denoiser, autoencoder, optional PEFT adapter (`adapter_path`) (:31-33); `hf_ckpt_path` default non-null overrides native `ckpt_path`/`ckpt_name`/`autoencoder_ckpt_path` unless `hf_ckpt_path=null` (:93); `hf_ckpt_revision` pins commit (:80-81); only release listed: `rfd4-proteina-flow-release-2026-10-19.ckpt` (:49). Training keys `pretrain_ckpt_path` vs `resume_ckpt_path`, `weight_loading`, `parameter_freezing` (:104-115) not relevant for inference. Checkpoint needs outbound HF access: on the work server huggingface.co is blocked (project CLAUDE.md), so use `HF_ENDPOINT=https://hf-mirror.com` or a local bundle [SUGGESTION].

### docs/contributing/developer-guide.md, AGENTS.md, skills
- developer-guide.md:174-197 (glycan/PTM vocabulary panel), :285-332 (tests/config layout): dev-oriented; no new inference flags.
- AGENTS.md:57-62, :84-93: agent rules for repo work (do not run unprompted heavy jobs; check `rfd4-evaluate` environment).
- skills/setup:34 (CUDA 13 model dependencies); skills/evaluate:126-138 (metric inventory, 44 entries); skills/campaign (SQLite ledger of campaigns); skills/package (TAR packaging of designs); skills/commitment-curves (analysis of when sequence/structure commit during sampling); skills/autoresearch (loop to tune settings automatically). None needed for a first binder run.
- cookbook.md:95-107, :133-140, :158, :197-200: recipes (refolding tag without container fails after writing designs).

## 3. Workflow facts for BINDER design against a glycosylated target
1. Task default (pb.md:8-12): target backbone-only internal-coordinate conditioning `C_CRDGRP`, full target sequence `C_SEQ`, hotspots `C_HOT`. One group for rigid multichain target; separate groups allow relative motion. Example `docs/how-to/input_prep/examples/condition_spec_ppi.yaml` (pb.md:18).
2. Recommended run line (pb.md:24-28): `recycle_strategy=medium/front_loaded num_replicates=8 batch_size=8 metrics_tags='[ppi_refolding,hotspot_conditioning]'`. Refolding needs the oracle environment; `hotspot_conditioning` requires hotspot input.
3. Glycans/PTMs: annotated-cif.md only says to preserve bonds, charges and PTM atoms in the input; developer-guide.md:188-190 says the 100-PTM/20-glycan panel is a test panel, not the model's configured vocabulary. Whether RFD4 can condition on a glycosylated N624 and design a binder that sits close enough to clash with a glycan: undocumented. Our Stage 1 is bare Asn (no glycan modelling), consistent.
4. Hotspots: annotate target atoms in the CIF (`C_HOT`); evaluate with `hotspot_conditioning` tag (obedience). [SUGGESTION] hotspots on N624 and neighbours (574,575,598,599,622-628 per project STATE), checking in the CSV that the Asn is in contact; this check is ours, not an RFD4 metric (undocumented that any shipped metric reports contact to a specific residue).
5. Output reading: `ppi.pass` plus `oracle_ppi.*` (ptm_coi, min_ipae_coi, overall_plddt) in `inference_metrics/per_example_metrics.csv`; binder = chain of interest, found automatically from conditioning (pb.md:43-44); cluster with foldseek after `save_chain_of_interest=true`.
6. Refolding with AF3/OF3: `refold.oracle_ppi` templates the target (:133-134); concept refolding.md:31-38. Cys/Pro: RFD4 has no AA restriction (project rule: filter or MPNN-replace; count must be 0).
7. Partial diffusion: use to redesign a promising binder locally (low t); inverse folding (`generation=inverse_folding`) replaces MPNN as the sequence designer but conflicts with our MPNN plan; undocumented whether it can bias away from C/P.
8. Search: reward-guided beam search could steer toward interface contact but adds cost and complexity; native backend only.

## 4. Contradictions / nuances vs main dossier
1. Metric entries: main dossier says 53; skills/evaluate SKILL.md:138 says 44. Unresolved (count method unknown).
2. CUDA: main dossier says CUDA 12 profile works; skills/setup SKILL.md:34 says "CUDA 13 model dependencies"; backends.md says BioIR needs CUDA 13. Our driver caps at CUDA 12.8 (project CLAUDE.md), so BioIR is out; native is fine.
3. Refolding tag without container: evaluate SKILL silently skips; cookbook.md:105-107 says it fails after designs are written. Both may be true for different paths; test in the dry run.
4. "13 glycan classes" vocabulary in main dossier vs developer-guide.md:188-190 (panel of 100 PTMs / 20 glycans is a test panel, not the configured vocabulary). Do not rely on glycan conditioning.
5. Guidance/contract_ca: confirmed as mechanics test only, matches the dossier's "off".

## 5. Not read / caveats
- origin/main 6306a21 changes (25 commits) not read; only the file list. rewards.md (search skill reference) and binder-in-10-lines.md changed there.
- skills/*/references/ and the other task files besides pb.md (for example antibody, enzyme, small molecule) not read; README/docs outside the scope list not read; source code not read.
- workflow.rst is mostly SVG; only labels/toctree read.
- python-api.md function names omitted here (see file).
- Per-file line numbers come from `cat -n` of each file; annotated-cif.md was first displayed with an offset of 95 (corrected), so its citations, where used, are real lines.
- Some defaults say "see file" or "undocumented" where I could not re-verify them after context compaction; verify against the cited line before use.
