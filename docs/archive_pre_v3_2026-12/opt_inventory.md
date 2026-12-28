# /opt inventory (read-only survey, 2026-11-20)
Method: `ls`, `cat`, `head`, `grep`, `ldd`, `python --version`, `gmx --version` on the work server as <USER> (group PRD), `timeout 60` each.
No GPU job, no sudo, no writes outside <DATA_ROOT>. All /opt files are `rwxr-x--- root:PRD` (PRD may read and execute, nobody writes).
Tags: [V] verified by command, [A] assumed/not tested. Nothing was run on the GPU, so "runs" means "should run", not "ran".
**Licence warning (quoted below): AF3 weights/outputs, Rosetta academic licence and ESM3-open are NON-COMMERCIAL. CLAUDE.md calls this a company server. Get a user/legal decision before any use.**

## AlphaFold 3
| field | value |
|---|---|
| path | /opt/soft/alphafold3 (code); alphafold3-models and alphafold3-db are EMPTY [V]; real files are inside alphafold3/models and alphafold3/public_databases |
| version | 3.0.1 [V] (pyproject.toml, src/alphafold3/version.py); .git HEAD 2e3703e82a9592efbb3fa76ca9e0714aedabacdb [V]; `git log` blocked by "dubious ownership", I did not change git config |
| install | conda env `/opt/soft/anaconda3/envs/af3`: Python 3.12.12, jax/jaxlib 0.4.34, jax_cuda12 plugin, nvidia-*-cu12 12.6.x wheels (cudnn 9.5.1), triton 3.1.0, jax-triton 0.2.0, dm-haiku 0.0.13, rdkit 2024.3.5, alphafold3 3.0.1, hmmer tools (jackhmmer, hmmbuild, hmmsearch) in env bin [V]. Source tree plus Dockerfile; no container image checked |
| driver 570 / A100 80GB | CUDA 12.6 wheels are within CUDA<=12.8; A100 is AF3's reference GPU [A, not run: GPU lock held by others] |
| weights | /opt/soft/alphafold3/models/af3.bin, 1146811260 bytes (1.1G) [V present; not loaded/validated] |
| databases | /opt/soft/alphafold3/public_databases, 627G [V]: uniref90_2022_05.fa 71.8G; mgy_clusters_2022_05.fa 128.6G; bfd-first_non_consensus_sequences.fasta 18.2G (small BFD); uniprot_all_2021_04.fa 108.4G; pdb_seqres_2022_09_28.fasta 233M; mmcif_files/ (dir, contents not listed); nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta 81.0G; rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta 228M; rnacentral_active_seq_id_90_cov_80_linclust.fasta 13.9G. Every name in fetch_databases.sh is present [V]; file integrity [A] |
| launch | No site wrapper or site README. README quotes Docker: `python run_alphafold.py --json_path=/root/af_input/fold_input.json --model_dir=/root/models --output_dir=/root/af_output` inside `docker run ... --gpus all alphafold3`. Docker is not usable without admin rights [A], so use the env [A, untested]: `/opt/soft/anaconda3/envs/af3/bin/python /opt/soft/alphafold3/run_alphafold.py --json_path=<in.json> --model_dir=/opt/soft/alphafold3/models --db_dir=/opt/soft/alphafold3/public_databases --output_dir=<DATA_ROOT>/pd/runs/<run>` |
| examples | af_input/fold_input.json, af_input/2pv7_data.json; af_output/2PV7 exists [V names only] |
| who | read+exec: root and group PRD only [V] |
| licence | LICENSE = CC BY-NC-SA 4.0 (code). WEIGHTS_TERMS_OF_USE.md: "The AlphaFold 3 model parameters and output are **only** available for non-commercial use by, or on behalf of, non-commercial organizations"; "You **must not** use nor allow others to use: AlphaFold 3 model parameters or output in connection with **any commercial activities, including research** **on behalf of commercial organizations**"; "You ***must not* publish or share AlphaFold 3 model parameters**". OUTPUT_TERMS_OF_USE.md repeats the non-commercial restriction [V] |
| risks | licence; first run = dry run on af_input/fold_input.json after nvidia-smi check; MSA search is CPU/RAM heavy; never copy af3.bin into git |

## Rosetta
| field | value |
|---|---|
| path | /opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main (extracted) + rosetta_bin_linux_3.13_bundle.tgz (19 GB, not unpacked by me); same tgz also in /opt/soft/DeepAAAssembly |
| version | 2021.16.61629 = Rosetta 3.13 [V from dir/tgz names; binary version not queried] |
| binaries | main/source/bin: 214 files, ALL `*.mpi.linuxgccrelease` (no non-MPI build) [V]. Present: rosetta_scripts, InterfaceAnalyzer, relax, fixbb, docking_protocol, score_jd2, score, cartesian_ddg, ddg_monomer, FlexPepDocking, loopmodel, remodel, enzyme_design, pmut_scan_parallel, glycan_info, glycan_clash_check, dock_glycans, glycosyltransfer [V] |
| PyRosetta | NOT present: env `rosetta` (Py 3.8.20) has only pip/setuptools/wheel; bundle has only PyRosetta.notebooks [V] |
| executes? | `ldd` on rosetta_scripts: all libs resolved (Rosetta libs in source/build, libmpi.so.40 in /lib/x86_64-linux-gnu); `ldd` on relax: no "not found" [V]. /usr/bin/mpirun exists [V]. Never executed [A that it runs] |
| how | `mpirun -np N <bin>/rosetta_scripts.mpi.linuxgccrelease @flags` or run directly as one process [A]; database in main/database [V] |
| licence | LICENSE.md: "made available through the University of Washington ("UW") for your internal, non-profit research use."; "If you wish to obtain Software for any commercial purposes, including fee-based service projects, you will need to execute a separate licensing agreement with the University of Washington and pay a fee."; "Your company may have obtained a separate license via negotiation ... in which case the terms of that license supersede the ones below." [V] |
| risks | licence (does the company hold a commercial one?); condition 1 "The Software remains at your institution"; MPI-only builds |

## ESM2 / ESM3
| tool | path / env | sizes | usable now? | licence (quoted) | risks |
|---|---|---|---|---|---|
| ESM2 | /opt/soft/esm2 has only test_esm2.py (esm2_t33_650M_UR50D); env esm2: Py 3.10.19, fair-esm 2.0.0, torch 2.7.0+cu128 [V] | 650M referenced in script only [V] | env yes [V]; ESM2 weights NOT found in /opt/data/models, script would download to a user cache [V absent there]; download via mirror needed [A] | fair-esm METADATA: "License: MIT" [V] | weights must be fetched into <DATA_ROOT> |
| ESM3 open | /opt/soft/esm3/esm3_first_run.py (calls HF login + download; not needed, weights are local); env esm3: Py 3.10.19, esm 3.2.1.post1 [V] | esm3-sm-open-v1: esm3_sm_open_v1.pth 2.8G, structure_decoder 1.2G, function_decoder 1.3G, structure_encoder 62M; folder 5.2G; .tar.gz 4.3G [V]. Parameter count (~1.4B) from memory [A] | should work by pointing own script copy at /opt/data/models/esm3-sm-open-v1 [A, not run] | Model card README: "This repository is under a MIT license". Installed package LICENSE.md contradicts: "Cambrian Non-Commercial License Agreement | ESM-3 Open Model (incl weights)"; "ESM3-open-small model has been moved under the Cambrian non-commercial license"; "For ESM3 commercial use, reach out to bd@evolutionaryscale.ai" [V]. Treat as NON-COMMERCIAL | licence conflict |

## /opt/data/models
| item | what | size | note |
|---|---|---|---|
| esm3-sm-open-v1/, models--EvolutionaryScale--esm3-sm-open-v1/, esm3-sm-open-v1.tar.gz | HF snapshot with data/ and weights/ | 5.2G, 5.2G, 4.3G [V] | same model, three copies |
| hub/ | HF-cache layout, only models--EvolutionaryScale--esm3-sm-open-v1 | 24K [V] | |
| CodonTransformer/ | HF files incl. model.safetensors 358 MB | 342M [V] | |
| version.txt | contains "1" | 1 byte | |

## Other tools (version only)
| tool | path | version | note |
|---|---|---|---|
| anaconda3 | /opt/soft/anaconda3 | conda 25.11.1 [V] | envs: af3, codon_transformer, deepaaassembly, esm2, esm3, gpu_env, gromacs, pesto, pytorch (Py 3.7.16), rosetta, schrodinger [V] |
| schrodinger2024 | /opt/soft/schrodinger2024 | "Schrodinger Suite 2024-1, Build 132" [V] | commercial; licence/usage rights not inspected |
| gromacs | /opt/soft/gromacs/2024.2 | `gmx --version`: GROMACS 2024.2 [V] | source and tar.gz also in /opt/soft |
| DeepAAAssembly | /opt/soft/DeepAAAssembly | README: antibody-antigen complex structure modelling (inter-chain distance prediction + Monte Carlo sampling) [V] | bundles AntiBERTy, PeSTo, voronota, UniRef30_2021_03; not for our task now |
| CodonTransformer | /opt/soft/CodonTransformer | README: transformer model for codon optimisation [V] | not for our task |

## Not done / could not read
- No GPU test of AF3, ESM or Rosetta (instruction). mmcif_files and af_output contents not listed. AF3 git tag unreadable (dubious ownership).
- Schrodinger and GROMACS licences not read.
