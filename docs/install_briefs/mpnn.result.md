# Result: ProteinMPNN + LigandMPNN install (tool id mpnn), 2026-11-20 UTC. Verdict: PASS (with one source patch)

## What ran
- scripts/server/install_mpnn.sh (resumable; log <DATA_ROOT>/logs/install_mpnn.log), scripts/server/smoke_mpnn.sh (log <DATA_ROOT>/logs/smoke_mpnn.log; run under `flock -s <DATA_ROOT>/tmp/gpu.lock`).
- Env <DATA_ROOT>/miniforge3/envs/mpnn (Py 3.11). Tools <DATA_ROOT>/pd/tools/LigandMPNN and <DATA_ROOT>/pd/tools/ProteinMPNN. Weights <DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params (118 MB, 15 .pt) plus ProteinMPNN repo weights in its clone (vanilla/ca, 7 .pt, ~50 MB). sha256 of all 22 files: end of install_mpnn.log (every file non-empty and loads with torch.load).
- Smoke outputs: <DATA_ROOT>/pd/runs/install_tests/mpnn/{lig,prot,native,nag_ctx1,nag_ctx0}.

## Versions
LigandMPNN commit 26ec57ac976ade5379920dbd43c7f97a91cf82de (no tags); ProteinMPNN v1.0.1 = 905b0081f3aa3404d7ac22174bc25710f9995ff8. torch 2.7.1+cu126, numpy 1.26.4, ProDy 2.6.1 (brief said 2.4.1; 2.6.1 installed fine), biopython 1.88, scipy 1.17.1, ml_collections 1.1.0, dm-tree 0.1.8. `pip check`: No broken requirements found.

## Smoke test (GPU, torch.cuda.is_available() True, T=0.1, 2 designs each)
| run | model | input | outputs (FASTA headers) |
|---|---|---|---|
| lig | ligand_mpnn v_32_010_25 | 1BC8 (Zn + DNA/RNA ligand atoms, 41 ligand res) | overall_conf 0.480/0.477, ligand_conf 0.540/0.543, seq_rec 0.473/0.484 |
| prot | protein_mpnn v_48_020 via LigandMPNN run.py | 1BC8 | conf 0.385/0.406, seq_rec 0.495/0.473 |
| native | ProteinMPNN protein_mpnn_run.py v_48_020, seed 37 | 5L33 chain A | score 0.868/0.811 (native 1.572), seq_recovery 0.396/0.462 |
| nag_ctx1 | ligand_mpnn v_32_010_25, atom context ON | 1HEW (hen lysozyme + 3 GlcNAc) | overall 0.516/0.518, ligand_conf 0.476/0.473, seq_rec 0.605/0.628 |
| nag_ctx0 | same, `--ligand_mpnn_use_atom_context 0` | 1HEW | overall 0.506/0.500, ligand_conf 0.416/0.425, seq_rec 0.605/0.620 |
Acceptance: all five runs finished and wrote FASTA with scores; recovery > 0.35 everywhere (1BC8 0.47-0.49, 5L33 0.40-0.46, 1HEW 0.60-0.63); GPU used; pip check clean.

## NAG (GlcNAc) context
- No tiny example shipped in the repos contains NAG (LigandMPNN inputs: 1BC8 Zn+DNA, 2GFB, 4GYT NA; ProteinMPNN: none). I downloaded public PDB 1HEW (RCSB, public data, no company data) to <DATA_ROOT>/pd/inputs/public/1HEW.pdb; it has 3 NAG residues (43 atoms).
- LigandMPNN reads every HETATM (non-water) as ligand context; NAG atoms were accepted without error. Switching context off lowers ligand_confidence (0.47 -> 0.42), i.e. the glycan atoms do feed the model. Sequence recovery is similar (those 1HEW NAG are non-covalent substrate analogues in the active site). This shows that sugar atoms work as context. It does NOT show a benefit for an N-linked glycan on Asn (covalent, different geometry); that needs a case on the real target. LigandMPNN also trains on a fixed ligand element set (see README) so unusual atoms may be skipped; not tested.

## Problems / deviations
1. `np.int` / `np.bool` / `np.object` aliases (removed in numpy >= 1.24) crashed `run.py` on import of openfold/np/residue_constants.py (the brief's numpy 1.26.4 is the cause). Fix: replaced by builtin int/bool/object in 3 files of the clone (openfold/np/residue_constants.py, openfold/np/relax/utils.py, openfold/data/templates.py; 6 lines, behaviour-neutral; `git diff` in <DATA_ROOT>/pd/tools/LigandMPNN shows it; original in <DATA_ROOT>/tmp/residue_constants.py.orig). First attempt, one fix, no further errors.
2. torch 2.7.1 instead of the repo-pinned 2.2.1: no error, outputs plausible; bitwise identity with 2.2.1 not tested (not expected to matter).
3. Test was run while the GPU was shared with our own prediction jobs (shared lock, ~34 GB in use); no other user's process involved. Runtime was seconds per run; peak memory not isolated.

## Licence check
LICENSE of both repos: MIT License (code). LigandMPNN README: code and model parameters under MIT. ProteinMPNN weights live in its MIT repo.

## Time
Smoke ~3 min wall incl. one failed start and the patch.
