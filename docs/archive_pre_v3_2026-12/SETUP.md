# Setup of the work server (living document)

Reach the server only through the Mac alias (`mac "ssh -o BatchMode=yes work '<cmd>'"`). Everything is installed under `<DATA_ROOT>`
(Rule 1); shared software under `/opt/soft` is read-only for us. Plan with sources: [install_plan.md](install_plan.md);
per-tool briefs and results: [install_briefs/](install_briefs/); tool one-liners and licences: [tools.md](tools.md);
shared software inventory: [opt_inventory.md](opt_inventory.md); predictor evidence: predictor_comparison.md (when written).

## Server layout (all under <DATA_ROOT>)
`miniforge3/` conda (one env per tool) · `pd/tools/` cloned code · `pd/weights/` weights · `pd/inputs/` targets · `pd/runs/<UTC-date>_<name>/` runs · `logs/` job logs · `hf_cache/` · `tmp/` (GPU lock: `<DATA_ROOT>/tmp/gpu.lock`).
Network: huggingface.co blocked (use `HF_ENDPOINT=https://hf-mirror.com`); PyPI/conda via the Tsinghua mirror; GitHub large downloads slow; download.pytorch.org fast.

## Rules for every install
Script `scripts/server/install_<tool>.sh` (resumable, log in `<DATA_ROOT>/logs/install_<tool>.log`, started with setsid nohup);
smoke test on a PUBLIC example; GPU tests only under `flock <DATA_ROOT>/tmp/gpu.lock`, after `nvidia-smi`; no MSA-server flags
(no sequence leaves the server); at most 2-3 fix attempts, then report; copy the exact commands into the result file and tools.md.

## Tool status
| Tool | Role | Version | Env | Licence (code / weights) | Status |
|---|---|---|---|---|---|
| Chai-1 | slow reliable complex/monomer prediction (glycans listed as supported) | 0.6.1 | `chai1` | Apache-2.0 / Apache-2.0 | installed; smoke test passed 2026-11-20 (1UBQ, CA RMSD 0.85 A, ptm 0.94, 43 s, 8.5 GiB; glycan input not yet tested), see install_briefs/chai1.result.md |
| Boltz-2 | ranking (ipSAE, ipLDDT), ReGlyco input | 2.2.1 | `boltz2` | MIT / MIT | installing; smoke test pending |
| RFD4-Proteina | binder backbone design | 0.0.3 (6306a210) | `rfd4` (incl. tmol 0.2.0) | BSD-3 / BSD-3 | installed on the CUDA-12 profile (torch 2.14.1+cu126), weights 1.74 GB local; generation smoke passed 2026-11-20 (monomer 100 aa 34 s; PD-L1 binder 93 aa 31 s); commit is bc004fe (not 6306a210 as briefed); glycan input untested; see install_briefs/rfd4_proteina.result.md |
| ProteinMPNN / LigandMPNN | sequence design | v1.0.1 / 26ec57a | `mpnn` | MIT / MIT | installed; smoke test passed 2026-11-20 (LigandMPNN 1BC8, ProteinMPNN 5L33, LigandMPNN with NAG context 1HEW; seq recovery 0.40-0.63, GPU), one numpy-alias patch in the LigandMPNN clone; see install_briefs/mpnn.result.md |
| AF2 (ColabDesign route) | fast high-throughput complex filter, no MSA database | pinned in script | `af2` | per install_af2 | installing |
| AFhall (AF2 multistate hallucination) | candidate design/filter: MCMC sequence hallucination with AF2 losses (no PyRosetta) | a4e0701 (2022) | `afhall` | NO LICENCE FILE (all rights reserved by default; clarify) / AF2 params CC BY 4.0 | installed; smoke test see install_briefs/afhall.result.md |
| AlphaFold 3 (shared) | prediction with local databases | 3.0.1 | `/opt/soft/anaconda3/envs/af3` | CC BY-NC-SA code; weights non-commercial terms | present, not run; use requested by user |
| Rosetta 3.13 (shared) | interface scores, `glycan_clash_check`, `dock_glycans` | 2021.16 | none | academic "internal, non-profit research use" | present, binaries not executed; no PyRosetta |
| ESM3-open-small / ESM2 | embeddings | 3.2.1 / 2.0.0 | shared envs | Cambrian Non-Commercial / MIT | present; ESM2 weights missing |
| tmol | GPU Rosetta energy (scoring, relax) | via RFD4 | `rfd4` | BSD-3 | with RFD4 |
| BindCraft, BoltzGen, GlycoShape/ReGlyco, RFdiffusion3 | alternatives / glycan filter | - | - | check | not installed (later) |

Status words are updated from each tool's `.result.md`; "installing" means no result has been checked yet.

## Prediction runs
Scripts and inputs for Factor C predictions: `scripts/predict/` (README there). DRY mode first, then FULL after approval.
