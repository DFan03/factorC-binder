# RFD4-Proteina: source-level part (evaluate, script_utils, af3 / search / metrics, issues)

**Bottom line: the main dossier's statement that the #59 `ppi.pass` bug is fixed is wrong. PR #60 is OPEN and unmerged; neither v0.0.3 (bc004fe) nor main (6306a21) contains the fix. With the recommended C_CRDGRP target conditioning, `ppi.pass` is 0 for every design. [SUGGESTION] Do not use `ppi.pass`; compute pass/fail ourselves from the raw columns (ptm_coi, min_ipae_coi, binder RMSD).**

Reader: a human checks every line. Items I could not verify are marked "undocumented/unverified". Line numbers refer to the v0.0.3 tree (read from the public repo release tarball; no repo code was run). Roots: `src/rfproteina/` = S, `configs/` = C.

## 1. Files and issues read

| Item | Read how | Commit |
|---|---|---|
| S/evaluate.py (271 lines) | full | v0.0.3 bc004fe |
| C/evaluate.yaml (29 lines) | full | bc004fe |
| src/script_utils/entrypoints.py, concatenate_sweep_results.py, sweep.py | full | bc004fe |
| S/metrics/utils/metrics_utils.py | l.233-610 (hotspot contacts, oracle+refold orchestration, apply_pre_oracle_filters) | bc004fe |
| S/metrics/metric.py | l.1-420 (tag logic, MetricManager) | bc004fe |
| S/metrics/oracles/pass_criterion_metric.py, oracle_metric.py | full | bc004fe |
| S/metrics/oracles/af3_oracle.py | l.253-387, 388-700, 698-782, 835-960 | bc004fe |
| S/af3/run_alphafold_batch.py, af3_apptainer.py | full | bc004fe |
| S/af3/af3_daemon.py | partial (env vars, timeouts, args) | bc004fe |
| S/af3/af3_runtime.py | l.183-340 | bc004fe |
| S/utils/chain.py | full | bc004fe |
| S/metrics/hotspots.py, sequence_adherence_metric.py, amino_acid_composition.py | head/functions only (see section 2) | bc004fe |
| C/metrics/** (all yaml: inline_metrics, pre_oracle_filters, pass_criteria, refolding_oracles af3/of3/af2, refolding_metrics) | full | bc004fe; main 6306a21 diffed |
| GitHub: issue list (all states, 27 issues), PR list (all states, 113 numbers) | titles | main |
| Issue/PR bodies read in this part | #59 (with comments), PR #60 (with diff), PR #101 body, #85, #99, #109, #65, #87, #86, #79, #102, #62, #64, #89, #92, #93 | main |
| Already read in main dossier | #110, #94, #85, #59, #60, #72, #81, #90 | |

Config diff main vs v0.0.3: only `pre_oracle_filters/all_pre_oracle_filters.yaml` differs (PR #101, merged 2026-11-13, NOT in v0.0.3). `pass_criteria`, `refolding_oracles/af3`, `refolding_metrics` identical.

## 2. Per module: options, defaults, thresholds, output columns

### 2.1 `rfd4-evaluate` (S/evaluate.py + C/evaluate.yaml)
Hydra `key=value`. Entry: `main_hydra` (evaluate.py:262-267); logic in `run_evaluate` (l.66-259).

| Option | Default | Effect | Source |
|---|---|---|---|
| `inputs` | required (`???`) | directory scanned recursively for structure files (incl. PDB); error if none | evaluate.py:77-80; evaluate.yaml |
| `out_dir` | required (`???`) | writes `evaluation_samples/` and `evaluation_metrics/` | evaluate.py:103-105 |
| `metrics_tags` | None | list or comma string. None = ALL metrics run; `[]` = only untagged metrics | evaluate.py:69-75, metric.py tag logic |
| `task_csv` | None | CSV with columns `designed_structure_path`, `task`; otherwise task="all" (warning) | evaluate.py:82-91 |
| `job_id`, `gen_njobs` | None, 1 | chunk the file list; chunk = ceil(total/gen_njobs); output suffix `_job{id}` | evaluate.py:93-106 |
| `compress_outputs` | False | `.cif.zst` instead of `.cif` for written CIFs | evaluate.py:68 |
| `delete_failing_pre_oracle` | False (in evaluate; generate path uses True default, proteina.py:1267) | deletes designs failing pre-oracle filters | evaluate.py:205 |
| `metrics.*` (inline_metrics, refolding_oracles, refolding_metrics, pass_criteria, pre_oracle_filters) | defaults in evaluate.yaml | each may be absent (None) and is then skipped | evaluate.py:108-119 |

Output: `evaluation_metrics/per_example_metrics[_job{N}].csv` (one row per design, merged design + refolding + pass columns, `.round(4)`), plus `evaluation_samples/` (symlinks to the input files, chain-only CIFs for Foldseek). Row metadata columns: `example_id` (= `{stem}_{8-char path hash}`), `dataset_name`, `task`, `designed_structure_path`, `output_base_dir`, `metrics_tags`, `designed_chain_path` (evaluate.py:142-148, 168).
Order: design metrics -> pre-oracle filters -> oracles+refold metrics+pass criteria (sorted by `token_count` ascending to limit recompiles, l.219-223) -> CSV. Ground truth for design metrics = `<stem minus _generated>_input.cif` next to the structure, if it exists (l.58-62, 173-178); for externally generated structures there is none.
Forced failure: if `pre_oracle_pass == 0`, every pass criterion applicable to the tags gets `pass = all_metrics_present = 0.0` (l.252-257).

### 2.2 Chain of interest (S/utils/chain.py)
`get_chain_of_interest` is a heuristic returning (chain, unambiguous). If ambiguous, `chain_of_interest=None` is passed to the metrics (evaluate.py:179-186) and every `*_coi` metric is then undefined (empty dict -> missing columns). [SUGGESTION] For external designs (e.g. MPNN-redesigned, refolded) check that the designed binder is the unique chain-of-interest in at least one test file before trusting `*_coi` columns. Exact heuristic: see chain.py (read; details not reproduced here, "undocumented" in the user docs).

### 2.3 Tag gating and pass criteria (S/metrics/metric.py, pass_criterion_metric.py)
- Metric runs iff: all `required_tags_all` present, at least one `required_tags_any` present (if specified), no `prohibited_tags` present. Metric with no tag fields always runs. Filters/pass criteria use the same rule.
- `PassCriterionMetric`: per-metric `min`/`max` (inclusive) / `min_exclusive`/`max_exclusive`, plus `min_of`/`max_of`/`mean_of` aggregation across keys. **A missing key gives `pass=0` and `all_metrics_present=0` (indeterminate, no deletion).** Output columns: `<name>.pass`, `<name>.all_metrics_present`.
- Consequence: a typo in a tag, or a metric that never ran, silently turns into pass=0 for every row.

### 2.4 Pre-oracle filters (C/metrics/pre_oracle_filters/all_pre_oracle_filters.yaml, v0.0.3)
| Filter | Tags | Threshold |
|---|---|---|
| unknown_residue_filter | none | `amino_acid_composition.n_generated_unknown_residues` max 0 |
| sequence_adherence_filter | required_any `design` | `sequence_adherence.n_violations` max 0 |
| unindexed_insertion_mapping_filter | required_all `unindexed` | n_unmapped_tokens max 0; n_sequence_mismatches max 0 |
| insertion_rmsd_filter | required_all `unindexed`, `insertion_rmsd_filter` | `unindexed_metrics.insertion_rmsd` max 1.0 |
| motif_rmsd_filter | required_all `motif_rmsd_filter` | `motif_rmsd.rmsd` max 1.0 |
| ligand_clash_filter | required_all `ligand_clash_filter`, prohibited `no_ligand` | ligand clash fraction (1.5 A) max 0 |
Written with the NOTE in the yaml: a filter whose metric did not run sees a missing key = failure that drops every design (non-deleting).
v0.0.3 gap (fixed only on main by PR #101): hard sequence constraints are skipped unless tag `design` is on; probability-0/1 violations not in the filter. For `evaluate` with `metrics_tags=[...]` that omits `design`, sequence adherence is not enforced. Relevant to Cys/Pro: RFD4 has no amino-acid exclusion that we can rely on (see issue #85, #110 and main dossier).

### 2.5 Inline design metrics (C/metrics/inline_metrics/design_metrics.yaml)
| Metric | Key defaults / thresholds | Tags |
|---|---|---|
| amino_acid_composition | aggregation mean; columns `n_generated_unknown_residues`, `ala_fraction`, `val_fraction`, `gly_fraction` (amino_acid_composition.py:38-40) | none |
| bond_length_metrics | verbose | required_any design; prohibited small_molecule_only, structure_prediction |
| clash_metrics | threshold 1.5 A | required_any design, structure_prediction |
| hotspot_obedience | `max_hotspot_distance: 4.5` in the yaml (the python function default is 7.0, hotspots.py:21-25; yaml wins in evaluate) ; returns NaN if no hotspots | required_any hotspot_conditioning |
| rasa_adherence, centroid_conditioning_adherence, interchain_interactions | defaults | rasa_/centroid_conditioning, interchain_interactions |
| sequence_adherence, sequence_probability_adherence | NaN if nothing sequence-conditioned (sequence_adherence_metric.py:61); columns `sequence_adherence`, `n_violations` | required_any design |
| sse_distribution / sse_accuracy | | design |
| design_motif_allatom_rmsd, design_unindexed_motif_allatom_rmsd | align/subset on `sa_mask('SA_CRDSRC')` | 3d_coordinate_conditioning / unindexed / internal_coordinate_conditioning |
Hotspot columns exist in two places: inline `hotspot_obedience` (4.5 A, on the generated structure) and the contact counting in metrics_utils.py (4.5 A, l.233+, as read earlier).

### 2.6 Refolding: oracle, AF3 runtime, cache (S/metrics/oracles/*, S/af3/*)
- AF3/OF3/AF2 oracles run in an Apptainer image; a warm worker over a Unix socket holds ~10 GB GPU memory (evaluate.py:215-216: metrics that cannot fire under the tags are never set up, so no worker starts).
- AF3 refold settings in the shipped config: single sequence (no MSA), 5 recycles, 1 sample, random seed (not fixed). The pass thresholds below were calibrated for exactly this setting. [SUGGESTION] Keep it for a like-for-like comparison with the paper, but note a random seed means results are not reproducible run to run; seed is undocumented as a user option in what I read.
- User CCD for glycans: custom codes `L:{index}` (af3_oracle.py region l.388-700). Whether glycosylated Asn inputs are refolded with glycan present: undocumented in what I read; not tested.
- Cache: keyed on existence of the confidence JSON in the output folder (oracle_metric.py:258-275, 471-482). Re-running into the same `out_dir` silently reuses old refolds; changing refold settings without a new `out_dir` returns stale results. Resume = this same mechanism.
- Output columns (oracle_metric.py:95-125, table): ptm, iptm, plddt-based and PAE-based columns, with `_coi` variants (chain of interest). The pTM/pLDDT values are on a 0-100 scale in the pass criteria (thresholds "80" means 0.80). Exact full column list: see oracle_metric.py:95-125.
- Orchestration: `run_oracle_refolding_and_pass_criteria` (metrics_utils.py ~l.400-610): oracle -> refolding_metrics (alignments to the generated/input structure) -> pass criteria; `prior_metrics` carry the design-stage columns.

### 2.7 Pass criteria (C/metrics/pass_criteria)
PPI (`ppi`): `ptm_coi >= 80`, `min_ipae_coi <= 1.5` (A), binder RMSD <= 2.5 where binder RMSD = `refolded_target_backbone_aligned_binder_rmsd` (C/metrics/refolding_metrics/all_refolding_metrics.yaml). That metric's `align_mask` is `~is_chain_of_interest & sa_mask('C_CRD') & is_protein_backbone`: it aligns on ABSOLUTE-coordinate-conditioned target atoms only. A target conditioned with `C_CRDGRP` (internal/group) has no `C_CRD` atoms, so the mask is empty, the metric returns an empty dict, the column is missing, and `ppi.pass = 0`, `ppi.all_metrics_present = 0` for every design (issue #59). PR #60 would change the masks to also include `sa_mask('SA_CRDSRC')` and add a warning; it is open, not in v0.0.3, not on main.
AME (`ame.pass`): also requires `oracle.min_ipae_coi < 1.5` in addition to backbone RMSD <= 2, motif RMSD <= 1.5 (issue #79, open; docs list only three criteria; the paper includes the iPAE criterion).

### 2.8 Search (S/search: beam_search.py 807 lines, vanilla.py, checkpoints.py)
Only skimmed at function level (not read in full): beam search validates explicitly selected metrics "without inferring dependencies" (beam_search.py:151); parameters taken from the model's inference config (l.213-215). Rewards: NaN metric is treated as -inf on main (PR #70, merged 2026-11-13); whether #70 is in v0.0.3 is unverified (my grep of S/search for nan found no handling in v0.0.3, suggesting it is NOT in v0.0.3). Not relevant for the default (non-BioIR) binder run.

### 2.9 script_utils
`entrypoints.py`: `generate()` wraps import warnings then calls `rfproteina.generate.main_hydra`; `initialize_metrics_worker` for spawned workers. `concatenate_sweep_results.py`, `sweep.py`: sweep helpers (read; not needed for our task). `generate_e2e_baselines.py`, `pymol_remote_visualize.py`, `run_gpu_regression_tests.py`: NOT read.

## 3. Issues and PRs

"In v0.0.3?" for PRs: yes/no determined by config/source difference where noted, else "unverified".

| # | Topic | Status | In v0.0.3? | Impact on our binder task |
|---|---|---|---|---|
| 59 | `ppi.pass` always 0 for C_CRDGRP targets | issue CLOSED, fix PR #60 OPEN (unmerged) | NO (not on main either) | HIGH: the shipped PPI pass flag is useless with the recommended conditioning; compute pass ourselves |
| PR 60 | SA_CRDSRC in PPI align masks + warning | OPEN, db37af5 | no | same; could be applied as a local patch to the yaml only (config, no code) [SUGGESTION] |
| PR 101 | hard sequence-probability filter independent of tags | MERGED 2026-11-13 | NO (yaml differs) | MEDIUM: with `metrics_tags` lacking `design`, sequence/AA constraints are not enforced in evaluate |
| 85 | C_SEQ_PROB_CYS/MET overwrite C_SEQ and C_CRD (unindexed motif) | OPEN | unverified | HIGH for our No-Cys rule: using C_SEQ_PROB_CYS=0 can wipe other conditions; check outputs for lost annotations; our rule is anyway enforced downstream (MPNN bias C:-100,P:-100) |
| 110 | exact target-sequence copying in PPI | OPEN (main dossier) | | see main dossier |
| 99 | remapping of fixed motif residues fails for some outputs (2 of 500 lost annotations; coordinates fine) | OPEN | unverified | LOW-MEDIUM: check every output CIF has annotations; ~0.4% rate in report |
| 109 | multichain annotated-CIF writing with several C_CRDGRP chains fails (traceback in `write_condition_spec_cifs.py`/`condition_spec.py`:609) | OPEN | unverified | MEDIUM if we condition more than one target chain/group (Factor C is a single chain; low) |
| 87 | YAML with fixed target segments + C_HOT: output is a monomer, no complex | OPEN | unverified | MEDIUM: reminds that a mismatched contig/C_IDX gives a silent monomer; check output has 2 chains |
| 65 | bond_length error for unindexed motif with gaps | CLOSED (answered: use C_IDX false groups) | n/a (usage) | LOW; Factor C target with unresolved gaps may trigger the same bond-length check; preserve gaps |
| 94 | backbone-internal conditioning gives stretched peptide bonds, missing Pro CD | OPEN (main dossier) | yes (0.0.3) | MEDIUM |
| 92, 93 | peptide/disulfide geometry defects in large conditioned complexes (1172 aa); recycling reduces but does not remove them | OPEN | reported on 0.0.3 | MEDIUM: relax (tmol FastRelax) after RFD4 is already in our workflow; check C-N distances |
| 79 | AME docs list 3 criteria, code needs 4 | OPEN | yes | LOW (enzyme task) |
| 86 | how to compute pLDDT / PAE_interaction from AF3 `confidences.json` | OPEN, no answer | n/a | LOW: our own ipSAE script does this |
| 102 | Atom37 C-alpha-relative features lack a reference-validity mask | OPEN | yes | LOW-MEDIUM: affects inputs with missing CA but present other atoms; unlikely for protein targets |
| 62 | cyclic peptides | OPEN, supported only via annotated CIF (tests/data/cyclic_peptides/cpsea_head_tail_4djs.cif.gz), no YAML | | none |
| 64 / 89 / PR 71, 77, 84 | BioIR beam search: oracle cache IDs reused across batches (-inf at step 60; single-GPU variant silently wrong); final-checkpoint survivors refolded again | issue OPEN; PR 77 closed; PR 71, 84 open | yes | none if BioIR/beam search is not used; if used, do not trust results [SUGGESTION: do not use BioIR with OF3 oracle on 0.0.3] |
| 72 / PR 73 | multi-GPU generation reuses RNG streams across DDP ranks (duplicate designs) | issue OPEN, PR 73 open | yes | HIGH for parallel generation: with `gen_njobs`/multiple GPUs the same seed can give duplicates; prefer different `seed` per process (undocumented whether `seed` is per-rank) and deduplicate outputs |
| 81 | high Ala fraction on exposed non-interacting face | OPEN (main dossier) | | `ala_fraction` column exists (amino_acid_composition.py:38) |
| 90 | single RTX 4090 | OPEN (main dossier) | | |
| 111 | choice of the two AE decoder variants | OPEN | | undocumented (not read in detail) |
| 106 | distributed metrics aggregation can stall on slow ranks | OPEN | yes | LOW (single GPU) |
| 63 | AF3/OF3 oracle fails at warmup with no diagnosable error when `--nv` does not populate libs | CLOSED | verify | MEDIUM: our server is Ubuntu 20.04/driver 570, Apptainer needed; check apptainer presence early |
| 61 | af2_apptainer hardcodes LD_LIBRARY_PATH | CLOSED | verify | LOW |
| 29, 30 | SIF filename wrong on `make setup`; OF3 worker rc=0 on published SIF | CLOSED | likely fixed (PR 27/58) | LOW |
| PR 69 | honor `delete_failing_pre_oracle` in generate | MERGED 2026-11-13 | unverified; v0.0.3 evaluate.py default False, proteina.py:1267 default True | check whether failing designs are deleted in generate (default True in the code I read) |
| PR 70 | NaN metric -> -inf in rewards | MERGED 2026-11-13 | probably not | none (beam search) |
| PR 104 | raise on `subset_to_examples` keys that match nothing | MERGED 2026-11-15 | probably not (v0.0.3 generate.py:184-235 has no check visible) | MEDIUM: a mistyped example id otherwise yields zero designs silently (unverified) |
| PR 91/95/100 | preserve unindexed motif conditioning across sequence redesign | 91, 100 closed; 95 OPEN | no | none for binders (no unindexed motif) |
| PR 105 | restrict apo/holo RMSD to the designed chain | OPEN | no | LOW |
| PR 96, 97, 98, 112, 82, 88, 74, 76 | af3_input import, MPS support, symmetry, M-CSA guide, cyclic tutorial, ESM reward, external reward pruning, no-container AF3 backend | open/closed | no | none |

No in-scope issue found on glycans/PTMs/ligand-glycan conditioning (only generic ligand/CCD handling). Search of titles: none on "glycan", "PTM", "Cys", "Pro" except #85 and #110. Not found = absence in titles, bodies of the remaining open issues were not all read (see section 6).

## 4. Pitfalls (silent failures, resume, seeds)

1. `ppi.pass` = 0 for every C_CRDGRP design, with no error (section 2.7). Also affects `refolded_target_aligned_binder_rmsd` (`sa_mask('C_CRD')` only), so the binder RMSD columns are missing too; check the CSV for empty columns before analysing.
2. Missing key = pass 0 (and `all_metrics_present=0`), never an exception. `all_metrics_present` is the only warning sign.
3. `metrics_tags=None` runs everything; `[]` runs only untagged metrics; any tag typo silently disables metrics.
4. `evaluate.py` swallows exceptions: parse failure -> file skipped with a log warning (l.138-140); design-metric exception -> only a warning, row continues (l.192-193); symlink/chain-CIF write failures -> warnings. Count rows of the CSV against input files.
5. Oracle cache keyed on confidence-JSON file existence: reuse of an `out_dir` returns old refolds regardless of changed settings.
6. AF3 refold is single-sequence, 1 sample, random seed (non-reproducible); thresholds (pTM >= 0.80, min iPAE <= 1.5, RMSD <= 2.5) are calibrated for that, not for MSA-based AF3 or other predictors. Do not mix with our own AF3/Chai-1 numbers without noting it.
7. DDP/multi-process generation can repeat RNG streams (#72, PR 73 open). Deduplicate sequences/backbones across shards.
8. Chain-of-interest heuristic can be ambiguous -> all `*_coi` metrics missing; evaluate does not warn loudly.
9. Sorting by `token_count` and the warm AF3 worker (~10 GB GPU): when sharing the single A100 with other jobs, account for this.
10. On evaluate, `delete_failing_pre_oracle=False` by default; in generate the code default is True (proteina.py:1267): inconsistent defaults; designs may disappear during generation.
11. Hotspot threshold differs between python default (7.0 A) and the shipped yaml (4.5 A); if someone calls the function directly the numbers differ.

## 5. Contradictions with the main dossier

- Main dossier says the #59 `ppi.pass` bug is fixed: WRONG. PR #60 is open, not merged in v0.0.3 or main 6306a21. [SUGGESTION] Correct the dossier and warn that the PPI pass flag is invalid for C_CRDGRP targets.
- Anything saying sequence constraints are enforced in evaluate by default: true only if tag `design` is active in v0.0.3 (fixed on main by #101).
- If the dossier says `delete_failing_pre_oracle` defaults to one value everywhere: it is False in evaluate.py:205 and True in proteina.py:1267.
- I did not find other contradictions; other claims were not re-verified one by one.

## 6. What I did not read

- `generate_e2e_baselines.py`, `pymol_remote_visualize.py`, `run_gpu_regression_tests.py`.
- `af3_daemon.py` beyond env vars/timeouts/args; `af3_oracle.py` l.1-252 and 783-834; `af3_runtime.py` outside l.183-340; of3/af2 oracle code (configs read only).
- `search/` modules only skimmed (beam_search.py, vanilla.py not read in full).
- `hotspots.py` after l.80, `sequence_adherence_metric.py` bodies, other metrics modules (sse, rasa, centroid, interaction, posebusters, foldseek, gearnet, cath, antibody).
- `metrics_utils.py` outside l.233-610; `metric.py` after l.420.
- Bodies of issues #63, #61, #29, #30, #72, #106, #111, #81 (partially), and PR bodies other than #60 and #101 (statuses from titles only); the v0.0.3 vs main status of #85, #99, #109, #87 fixes is not established (they are open issues without a merged fix).
- v0.0.3 vs main membership of PRs #69, #70, #104 inferred from file contents, not from git history (the extract has no .git); verify with `git merge-base --is-ancestor <sha> bc004fe` in a clone.
- No repo code was run; no company data was used.
