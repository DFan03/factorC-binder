# NVIDIA BioNeMo agent-toolkit skills vs our install scripts (2026-11-20)

Source: github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit (public; licence field NOASSERTION, skills declare Apache-2.0 AND CC-BY-4.0), main branch pushed 2026-11-05.
Read: nim-skills/boltz2-nim, proteinmpnn-nim, rfd4-proteina-nim (SKILL.md + references). The repo has no Chai-1 skill, no LigandMPNN skill,
no AF2 skill. The Claude Science docs list Chai-1/AF2/LigandMPNN skills; their texts were not found in this repo (not read).

## What these skills are
NIM wrappers: they call NVIDIA's hosted API (whole PDB / sequence uploaded) or a Docker NIM container. They are not source-install guides.
For us: hosted = forbidden (company data stays on the server); Docker NIM = no docker, no NGC route on the server. Not usable as tools; usable as reference.

## Comparison
| Item | Skill says | Our scripts | Action |
|---|---|---|---|
| Boltz-2 defaults | recycling 3, sampling 50, samples 1, step_scale 1.638 | run_boltz2.sh: recycling 3, sampling 200, seeds loop | keep ours (more sampling steps than their default); record step_scale default in the run log |
| Boltz-2 limits | <=12 polymers, 20 ligands, 4096 aa | full mature 1019 aa + 2 chains: inside limits | none |
| Boltz-2 validation | one confidence entry per sample, low confidence must be reported, affinity only a triage signal | analyse.py collects confidence | add check: n structures == diffusion_samples |
| Chai-1 | no skill in repo | chai_fold.py: 3 recycles, 200 steps, no MSA/template server | nothing to compare |
| ProteinMPNN options | num_seq 1-100, sampling_temp list, omit_AAs, fixed/tied/bias positions, soluble model, min ~3 GB VRAM | native flags exist in v1.0.1; smoke_mpnn.sh only checks that it runs (2 seqs, T=0.1) | smoke: also check omit_AAs honoured, count of designed seqs excludes the native row |
| MPNN validation | score only for designed seqs (not WT); fold-back check with Boltz-2/OF3 before calling a design useful | no fold-back step yet | add to design pipeline: fold-back with Chai-1 / Boltz-2 / AF2 |
| RFD4 task | binders use task `generation`; input annotated mmCIF or condition_spec; old contigs/hotspot_res are NOT valid | our smoke test uses the repo's monomer benchmark config | add a binder smoke test from the repo's own example config |
| RFD4 results | designs are "unvalidated candidates"; no built-in refolding oracle (check model.oracle) | none | keep refolding step in our pipeline (AF2/Chai-1); no apptainer so no repo oracle |
| RFD4 schedule | thinking_medium default | not set | check repo configs for equivalent |
| NIM weights | Boltz-2 NIM first start ~30 GB | our Boltz-2 weights 6.2 GB | different packaging, not compared further |

## Unknown / not verified
Whether NIM Boltz-2 container version 1.6.0 corresponds to pip boltz v2.2.1; content of the Claude Science Chai-1/AF2/LigandMPNN skills.
