# chai_hall: Chai-1 hallucination (directed evolution by sampling) for binders to Factor C N624

Copy of the AFhall idea on Chai-1, without gradients: annealed Metropolis Monte Carlo on the binder sequence, each proposal scored by a full Chai-1
prediction of the complex (target Sushi4 574-636, chain A; binder chain B). Design notes, measured numbers and limits:
`docs/install_briefs/chai_hall.result.md`.

## Loop (per chain, chains run in lockstep)
1. Choose n_mut positions (stepped decay `mutation_rate` 3-1) from the interface (plus a small fraction `p_nonint` outside), draw residues by
   ProteinMPNN conditional sampling on the current predicted complex (default; target and all other binder residues fixed) or uniformly /
   frequency-adjusted. Cys and Pro are never sampled; a proposal containing C/P is BLOCKED and never scored; every accepted/final sequence is asserted C/P-free.
2. `proposals_per_step` proposals are scored in a pool of persistent Chai-1 worker processes (each holds `flock -s` on <DATA_ROOT>/tmp/gpu.lock).
   Each proposal = one trunk pass + `n_samples` diffusion samples (the trunk is deterministic, so the sample spread is diffusion noise); terms are averaged.
3. Hard gates per sample (all `gate_min_frac` of samples must pass, else GATE-REJECT): (a) an N624 side-chain heavy atom within `n624_contact_dist`
   (4.5 A) of a binder heavy atom, (b) at least 2 binder residues with CB within 8 A of N624 CB (the Asn is part of the interface).
4. The best gate-passing proposal faces a Metropolis test: effective delta = (loss_new - loss_cur) + margin; accept if < 0, else with exp(-delta_eff/T).
   T = T_init * 0.5^(step/half_life) (AFhall schedule). The current state is re-scored with fresh seeds every `refresh_every` steps and its loss is the
   running mean (counters winner's curse from selecting the best of B noisy proposals).
5. At the end the top `final_top_k` distinct accepted sequences are re-scored with fresh seeds (`final_samples`) -> `candidates.tsv`, `final/*.pdb`.

## Score (lower = better, weighted mean of terms mapped to ~[0,1]; AFhall names where they exist)
`plddt` (binder), `ptm`, `iptm`, `ipsae` (Dunbrack, from Chai PAE + sequence of both directions, PAE cutoff 10), `i_pae` (mean inter-chain PAE / 32),
`i_con`, `pae`, `dual` (AFhall plddt+ptm), `intra` (crude Rg/clash proxy, not an energy). Default `plddt,iptm,ipsae,i_pae,ptm` weights `1,1,2,1,0.5`.

## Run
```
# tests (CPU, chai1 env)
<DATA_ROOT>/miniforge3/envs/chai1/bin/python -m pytest scripts/hallucination/chai_hall/tests -q
# job (work server; log <DATA_ROOT>/logs/chai_hall_<name>.log)
bash scripts/hallucination/chai_hall/run_chai_hall.sh my.yaml [key=value ...]      # see config_example.yaml
# noise / timing / concurrency, ipSAE check vs Dunbrack ipsae.py, held-out AF3 re-prediction
python measure.py --config my.yaml --out DIR      python validate_ipsae.py --config my.yaml --out DIR      python validate_af3.py RUN_DIR
```
Resume: re-run the same command with the same `run_dir`; chains continue from `chains/*.json` and `progress.json`.

## Outputs (run dir <DATA_ROOT>/pd/runs/<date>_chai_hall_<name>/)
`steps.tsv` (one row per chain and step: accepted, reason, T, mutations, loss, delta, p, u, terms, seed SDs), `proposals.tsv` (every proposal incl. BLOCKED /
GATE_REJECT), `accepted/chain*_step*.pdb`, `candidates.tsv`, `final/`, `config.json`, `chains/`. Log lines: INIT, ACCEPTED, REJECTED, BLOCKED, GATE-REJECT, REFRESH, PROGRESS (done/total/ETA), FINAL.

## Optional tmol hook
`tmol_mode: final|accepted` runs scripts/design/tmol_n624_energy.py (env rfd4, 10 A N624-vs-binder energy, mode raw) on final candidates / accepted steps;
`tmol_max_energy` flags `tmol_ok` in candidates.tsv. Not used inside the accept decision.

## Known limits
Chai-1 scores its own predictions (self-consistency bias) - hence the held-out AF3 check. Sampling noise of one prediction is not small (see result.md);
the margin/N recommendation comes from the measured SD. ProteinMPNN proposals need a plausible current structure; steps where MPNN returns the current residues fall back to random substitutions.
