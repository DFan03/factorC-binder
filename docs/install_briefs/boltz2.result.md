# Result: Boltz-2 install (tool id boltz2), 2026-11-20 UTC. Verdict: PASS (with deviations)

## What ran
- scripts/server/install_boltz2.sh (resumable; log <DATA_ROOT>/logs/install_boltz2.log), scripts/server/smoke_boltz2.sh + boltz2_rmsd.py (log <DATA_ROOT>/logs/smoke_boltz2.log).
- Env <DATA_ROOT>/miniforge3/envs/boltz2, tool <DATA_ROOT>/pd/tools/boltz2, weights/cache <DATA_ROOT>/pd/weights/boltz2 (= BOLTZ_CACHE via activate.d hook, with HF_HOME / HF_ENDPOINT).

## Versions
boltz 2.2.1 (editable), commit cb04aeccdd480fd4db707f0bbafde538397fa2ac (v2.2.1), torch 2.7.1+cu126, numpy 1.26.4, gemmi 0.6.5, pytorch-lightning 2.5.0, cuequivariance 0.13.0, cuequivariance-ops-cu12 0.11.0, cuequivariance-ops-torch-cu12 0.11.0, cuequivariance-torch 0.13.0, nvidia-cudnn-cu12 9.5.1.17, rdkit 2026.9.2. `pip check`: "No broken requirements found". [cuda] extra kept (no fallback torch needed).

## Weights (sizes match the brief) and sha256
- boltz2_conf.ckpt 2286561469 B  090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1
- boltz2_aff.ckpt 2062139170 B  dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e
- mols.tar 1855662080 B  39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7 (extracted to mols/, 45227 entries, as main.py does)
- ccd.pkl 345859128 B  2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4
Source hf-mirror.com; official hashes not checkable (mirror gave no x-linked headers / 503), only sizes.

## Smoke test (ubiquitin 1UBQ sequence, msa: empty, no MSA server, HF_HUB_OFFLINE=1, proxies unset)
`boltz predict in.yaml --out_dir out --accelerator gpu --devices 1 --recycling_steps 1 --sampling_steps 50 --diffusion_samples 1 --num_workers 4 --seed 42`
- No download attempted (ran offline, completed). cif + confidence json written (<DATA_ROOT>/pd/runs/install_tests/boltz2/out).
- confidence_score 0.928, ptm 0.920, complex_plddt 0.930; mean pLDDT from cif 93.0.
- CA RMSD vs 1UBQ (76 CA, Kabsch): 0.95 A.
- Runtime 50 s wall (incl. startup); peak GPU memory 40047 MiB for ALL processes, the GPU was shared with two Chai-1 jobs and an AF3 job (same account), so Boltz's own share is not isolated.

## Constraints in yaml (docs/prediction.md, not tested)
Line 90: "The `bond` constraint specifies covalent bonds between two atoms (`atom1` and `atom2`). It is currently only supported for CCD ligands and canonical residues, ..." (line 34 shows the `- bond:` yaml entry). No glycan entity type.

## Deviations / problems
1. github.com:443 timed out for git clone (2 tries); fell back to codeload tarball for v2.2.1 (commit from git get-tar-commit-id). Not a git checkout.
2. Unconstrained `pip install boltz[cuda]` resolved torch 2.15 + nvidia cu13 libs (useless on driver 570); killed, reran with constraint `torch==2.7.1` (<DATA_ROOT>/tmp/boltz2_constraints.txt, now in the script). torch stayed 2.7.1+cu126.
3. Two copies of the installer ran at once (coordinator relaunch + mine), both wgetting boltz2_conf.ckpt: file became 2332538619 B (corrupt), script's size check caught it; deleted, redownloaded once, size ok.
4. GPU was not idle for the smoke (other jobs of the same user, none of another user); test ran anyway, no exclusive lock contention seen; run launched with `flock -s` by the coordinator.
5. New files were `git add -N` only (intent-to-add) so sync_to_server.sh includes them; nothing committed.
6. Mac hit its process limit during part of the work (sync retries).

## Licence check
LICENSE in tag: MIT. README: "All the code and weights are provided under MIT license ... academic and commercial uses".

## Time
About 3 h wall, mostly waiting (pip resolve loops, ~3 MB/s weight download: 6.2 GB in ~28 min, smoke 50 s).
