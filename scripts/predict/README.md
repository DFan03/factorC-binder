# Factor C structure prediction (Chai-1, Boltz-2, AlphaFold 3)

Status: scripts written, nothing run. NO job was started; checks done = `bash -n` and `python -m py_compile` only.
All compute on the work server; sequence stays there (inputs are generated server-side from the synced FASTA).

## Run order (server, after `python3 scripts/ops.py sync-server`)
1. `python scripts/predict/make_inputs.py` (stdlib) -> `<DATA_ROOT>/pd/inputs/factorC/` (af3/, chai1/, boltz2/, list_*.tsv, manifest.json).
2. `bash scripts/predict/fetch_afdb.sh` (public accession P28175 only, one external request to alphafold.ebi.ac.uk: confirm you accept this; reachability from the server is unknown).
3. DRY: `setsid nohup bash scripts/predict/run_all.sh DRY > <DATA_ROOT>/logs/predict_all.log 2>&1 < /dev/null &`
   Sushi4_bare, 1 seed, 1 sample per tool, outputs in `<UTC-date>_factorC_predict_dry/` (deviation: separate dir so FULL does not skip). AF3 DRY runs its own data pipeline on Sushi4 (tests pipeline + inference).
4. Report dry results, then FULL: `... run_all.sh FULL` (or one tool: `run_all.sh FULL chai1`). Output `<DATA_ROOT>/pd/runs/<UTC-date>_factorC_predict/<tool>/<construct>/`. Set `RUN_DIR=` to resume a run started on another date.
5. `python scripts/predict/analyse.py --run-dir <RUN_DIR>` in env `chai1` (or af3; numpy only) -> `<RUN_DIR>/analysis/factorC_site_confidence.csv`; copy to repo `results/` via the Mac.
Optional MSA variant for Chai-1/Boltz-2 (FULL only): after AF3 stage 0, `python make_inputs.py --af3-msa-json <RUN>/af3_msa_cache/msa_full/msa_full_data.json --msa-variants` in env chai1 (needs pandas), then `WITH_MSA=1 run_all.sh FULL chai1 boltz2`.

Guards in every run script: UTC, GPU lock `flock <DATA_ROOT>/tmp/gpu.lock`, `nvidia-smi` check (abort if a process of another user), threads capped at 32, taskset NUMA0, resumable (done markers), log `<DATA_ROOT>/logs/predict_<tool>.log` with done/total/ETA. No MSA/template server flag is used anywhere; HF offline. AF3 jackhmmer: 4 parallel searches x 8 cpu = 32 threads, x16 = 64 only if load1 < 8.

## Constructs (configs/predict/constructs.json, UniProt numbering)
full (26-1019 = zymogen), activated (A 26-762 + B 763-1019), CTLD, Sushi4, CTLD-Sushi4, Sushi4-Sushi5, S1, Sushi5-S1 with +-10 aa flanks around the brief's ranges (clipped to 26-1019). Glycans: bare, NAG, M3G2 (Man3GlcNAc2) at each key site (523, 624, 767) inside the construct and all key sites together (only if >=2 present). 32 AF3/Chai-1 inputs, 8 Boltz-2 (bare). Activated state has no glycan variants (deviation: not requested).

## Tool syntax
- AF3: json v2, glycan = ligand `ccdCodes ["NAG","NAG","BMA","MAN","MAN"]`, `bondedAtomPairs` [[A,idx,ND2],[G,1,C1]], [[G,1,O4],[G,2,C1]], [[G,2,O4],[G,3,C1]], [[G,3,O3],[G,4,C1]], [[G,3,O6],[G,5,C1]]; 5 seeds x 5 samples, 10 recycles. MSA: pipeline once on full-length (`--norun_inference`), cached `_data.json`, cropped per construct into `unpairedMsa` (`pairedMsa ""`, `templates []` except full-length), `--resolve_msa_overlaps=false`.
- Chai-1 (read from clone README, examples/covalent_bonds): fasta `>glycan|name=g523` + `NAG(4-1 NAG(4-1 BMA(3-1 MAN)(6-1 MAN)))`, restraints csv row `A,N498@N,C,@C1,covalent,1.0,0.0,0.0,protein-glycan,bond1` (residue index local to the chain). Driver `chai_fold.py` (Python API; CLI has no restraints), 3 seeds x 5 samples, 3 recycles, 200 steps, PAE saved as npy. MSA only as local `<sha256(seq)>.aligned.pqt` (cols sequence, source_database, pairing_key, comment; first row `query`).
- Boltz-2: yaml `msa: empty`, no glycans (no native glycan entity; bond constraints only CCD ligands/canonical residues), `--seed`, `--write_full_pae`. Local MSA = a3m path in `msa:` (AF3 a3m with lowercase insertions).

## Native inter-chain disulfide (activated state)
AF3: impossible (bonds within/between polymers unsupported). Chai-1: authors did not evaluate intra-chain bonds; not set. Boltz-2: bond constraint `SG-SG` between canonical residues should work: set `interchain_disulfide` in the config (Cys pair not in the brief, take from UniProt) -> extra `activated_bare_ssbond` input. UNTESTED.

## Analysis notes
pLDDT from CA B-factor (0-1 scaled to 100 if needed); PAE protein tokens first (one per residue); relative SASA = Asn residue SASA / 195 A^2 (Tien 2013), reported with and without glycans plus absolute side-chain SASA (deviation: whole-residue reference). Reference model: AF-P28175-F1 from AlphaFold DB, domain-wise superposition.

## UNTESTED / unknown
Everything. Runtime per tool: unknown until the dry run. Open points: AF3 flags verified by reading run_alphafold.py only; Chai-1/Boltz-2 envs were still installing (no result files), commands taken from clones' docs; AF2: no install result, not included. Licence: AF3 weights/outputs are non-commercial only (docs/opt_inventory.md) and the server is a company box: needs your decision before any AF3 run. `tests/test_predict_inputs.py` exists but was not run (brief allowed compile checks only).
