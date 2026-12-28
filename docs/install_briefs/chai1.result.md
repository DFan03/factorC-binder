# Result: Chai-1 install (2026-11-20) -- PASS

## Versions actually installed
- chai_lab 0.6.1 (tag v0.6.1, commit 8d5ac0f93e9b6ea4c3a6545c253a6381c0f3694b, matches the brief; verified with `git get-tar-commit-id` on the tarball; stored in <DATA_ROOT>/pd/tools/chai1/COMMIT_ID)
- env <DATA_ROOT>/miniforge3/envs/chai1: Python 3.11, torch 2.6.0+cu126, rdkit 2024.9.6, gemmi 0.6.7, numpy 1.26.4
- weights <DATA_ROOT>/pd/weights/chai1 (CHAI_DOWNLOADS_DIR, set in env activate.d hook together with HF_HOME/HF_ENDPOINT)

## Licence check
README "Licence": "Chai-1 is released under an Apache 2.0 License (both code and model weights), which means it can be used for both academic and commerical purposes, including for drug discovery." LICENSE = Apache 2.0. No deviation.

## Commands
- `bash <DATA_ROOT>/protein-design/scripts/server/install_chai1.sh` (detached via setsid nohup; log <DATA_ROOT>/logs/install_chai1.log): source -> `conda create -y -n chai1 python=3.11 pip` -> `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126` -> `pip install -e <DATA_ROOT>/pd/tools/chai1` -> `pip check` ("No broken requirements found") -> weights via `wget -c` with size check + sha256.
- Smoke: `flock <DATA_ROOT>/tmp/gpu.lock bash scripts/server/smoke_chai1.sh` (log <DATA_ROOT>/logs/smoke_chai1.log; run dir <DATA_ROOT>/pd/runs/install_tests/chai1). Core call: `chai-lab fold ubq.fasta out --num-trunk-recycles 1 --num-diffn-timesteps 50 --num-diffn-samples 1 --no-use-msa-server` under `CUDA_VISIBLE_DEVICES=0 taskset -c 0-47,96-143`.

## Weights (all sizes equal Content-Length / brief)
| file | bytes | sha256 |
|---|---|---|
| conformers_v1.apkl | 124,726,115 | f2161256b565bbd84198da8b3e3d3978ae2f179f778d0995cd135c4c0c57c41f |
| models_v2/bond_loss_input_proj.pt | 5,502 | 98f3b2e415d11e460a684cdbfc213ca80447308022b1953cc5326ad468948851 |
| models_v2/confidence_head.pt | 55,259,496 | 82a4ac9f934fdd0e73870150f508cecbe010c1383234bdadcaa70d57323deb6b |
| models_v2/diffusion_module.pt | 476,546,304 | bd77cf4095ad6b8a4eae7e390d01d24be1ebd819922ca3f28e8744f9945c9cad |
| models_v2/feature_embedding.pt | 4,587,962 | 58600fb282827ee105b4bf33845c2eb2dce2a7d2ba7582951f76c9290c66c019 |
| models_v2/token_embedder.pt | 6,286,772 | 60cada19fd9c77d8298131a00368d162b6bc7d3c836dd36c715db04d21f7bbde |
| models_v2/trunk.pt | 633,042,135 | b7a08e104455f76491088a5eeaea9bb95a08168c48969b0b892971346e51ccbc |
| esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt | 5,678,940,466 | 074673b97e1c1ff9c3cf949294749dd446ad1c83cee50a466b4841bb4d89c27a |
Download speed about 5-6 MB/s from chaiassets.com.

## Smoke test (public 1UBQ, single sequence, no MSA/template server)
nvidia-smi before: only Xorg (system graphics, 4 MiB each), no compute process of another user.
```
INFO:chai_lab.data.dataset.inference_dataset:[fasta] [ubq.fasta] protein|name=ubq 76
Trunk recycles: 100% 1/1 [00:02]
Diffusion steps ... 49
saved cif file to out/pred.model_idx_0.cif
Score=0.1872
runtime_s=43
peak_gpu_mem_MiB=8548
{'aggregate_score': 0.1871606, 'ptm': 0.93580294, 'iptm': 0.0, 'has_inter_chain_clashes': False}
n_CA=76 CA_RMSD_A=0.853
```
Colabfold string count in the smoke log: 0 (no MSA server contact). Runtime 43 s includes model load from local weights. GPU processes after: none.

## Acceptance
(a) pip check clean: yes. (b) .cif exists: yes. (c) CA RMSD vs 1UBQ 0.853 A (< 2 A; Kabsch, 76 CA, scripts/server/ubq_rmsd.py), ptm 0.936: yes. (d) 43 s, 8.5 GiB peak: yes. (e) all weights present with expected sizes: yes. (f) no api.colabfold.com in log: yes. Note: the aggregate_score 0.187 is low because it is ranking score with iptm=0 for a monomer; ptm is the meaningful number. Per-residue pLDDT was not printed.

## Deviations from the brief
1. github.com:443 timed out from the server; the tag was fetched as a codeload.github.com tarball (same tag, commit verified), so no .git in the clone.
2. torch 2.6.0+cu126 instead of 2.7.1: the tag's requirements.in pins `torch>=2.3.1,<2.7` (and `rdkit~=2024.9.5`, not 2025.09.6 from the plan), so 2.7.1 would break pip check.
3. sync_to_server.sh only syncs git-tracked files, so the new scripts were rsynced directly the first time.
4. Several ssh failures ("exec request failed") were caused by Mac overload, not by the server; the smoke test was relaunched once after the first launch never started.

## Glycan input syntax (from examples/covalent_bonds/README.md in the clone; not run)
FASTA entity type `glycan`, CCD codes with bond syntax `parent(src-dst CHILD)`: 
```
>protein|example-protein
...N...
>glycan|example-single-sugar
NAG
>glycan|example-dual-sugar
NAG(4-1 NAG)
>glycan|branched-glycan
NAG(4-1 NAG(4-1 BMA(3-1 MAN)(6-1 MAN)))
```
`4-1` = bond between O4 of the preceding ring and C1 of the next ring. Protein-glycan covalent bond goes in a restraints file (`--constraint-path`):
```
chainA|res_idxA|chainB|res_idxB|connection_type|confidence|min_distance_angstrom|max_distance_angstrom|comment|restraint_id
A|N436@N|B|@C1|covalent|1.0|0.0|0.0|protein-glycan|bond1
```
Example in the clone: examples/covalent_bonds/predict_glycosylated.py (+ bonds.restraints, based on PDB 1AC5). Leaving hydroxyls of sugar rings are dropped automatically. Not tested here.
