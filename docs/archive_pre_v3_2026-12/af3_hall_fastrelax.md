# af3_hall `--fastrelax`: tmol relax of every predicted state before scoring

Added 2026-11-26 (commit `7c20d44`). Code: `scripts/hallucination/af3_hall/relax.py` (client), `relax_tmol_worker.py` (worker), hook in `predictor.py::AF3Predictor.predict_state`. Tests: `tests/test_af3_glyco_hall.py` (`test_fastrelax_*`).

## What it does and when to use it
Off by default. With `--fastrelax`, every AF3-predicted state of every MCMC candidate (accepted or not) is relaxed with tmol 0.2.0 (GPU, beta2016) **before** it is scored. The relaxed CIF replaces the AF3 CIF for everything downstream: scoring, proposals, `cur_*.cif` / `best_*.cif`. The raw AF3 CIF stays next to it (`<name>.cif`, relaxed = `<name>_relaxed.cif`, metadata = `<name>_relaxed.relax.json`).

- **Does NOT change AF3 confidence metrics.** pLDDT, pTM, ipTM, ipAE and ipSAE come from the model outputs (confidence heads, PAE), not from the coordinates. Relaxing the structure cannot move them.
- **Changes structure-derived metrics only:** contacts, H-bonds, clash counts, RMSD to a reference, SASA / shape complementarity, and any energy-based or physics-based binder metric. Use `--fastrelax` when the loss or the ranking uses such terms; for pure-confidence losses (`dual`, ipSAE-only) it only adds cost.
- Currently relax metadata (`E_before`, `E_after`, `ca_rmsd`, `relax_sec`) is saved per state but no energy term is added to the loss or to `steps.jsonl`. An interface-energy metric (complex minus separated chains) is the natural next step and is NOT implemented.

## Options
| CLI flag | Config key | Default | Meaning |
|---|---|---|---|
| `--fastrelax` | `fastrelax` | `false` | Turn the feature on. |
| `--relax-scope all\|shell` | `relax_scope` | `all` | `all`: whole-complex Cartesian FastRelax (tmol `relax_pose_stack`, every atom free). `shell`: tmol `relax_shell`, backbone fixed, repack + minimise side chains of the residues of the mutable chain(s) within `relax_shell` A of the other chains. |
| `--relax-repeats N` | `relax_repeats` | `1` | FastRelax repeats (`all`) / repeats (`shell`). 2 repeats gave no meaningful extra energy gain in a test. |
| | `relax_shell` | `8.0` | Shell radius in A (`shell` scope only). |
| | `relax_cartesian` | `true` | Cartesian (true) or torsion-space (false) minimisation for `all`. |
| | `relax_on_fail` | `raise` | `raise` = stop the run; `skip` = keep the raw AF3 structure for that state and write `ok: false` into the `.relax.json`. |
| | `relax_python` | `<DATA_ROOT>/miniforge3/envs/rfd4/bin/python` | Interpreter of the env with torch + tmol (the AF3 env is JAX-only). |
| | `relax_device` | `cuda:0` | Device for the worker. |
| | `relax_timeout_s` | `900` | Per-call timeout; a dead/hung worker is restarted once, then the failure policy applies. |

Config keys can also be given as `key=value` overrides (e.g. `fastrelax=true relax_scope=shell`).

## Example
```
MODE=dryrun CFG=scripts/hallucination/af3_hall/config_abpos_small.yaml STEPS=3 ALLOW_FOREIGN_MAX_MIB=8000 \
  bash scripts/hallucination/run_af3_glyco_evolve.sh fastrelax=true relax_scope=all
# or directly: run_af3_glyco_evolve.py --config <yaml> --fastrelax --relax-scope shell --relax-repeats 1
```
The run log ends with a summary line: `fastrelax(tmol, scope=all, repeats=1): ok=N fail=M relax_total=S s`.

## Why tmol and not Rosetta FastRelax
- Rosetta 3.13 on `/opt/soft/rosetta` is licensed "academic, internal non-profit research use"; this is company work. There is no PyRosetta, so it would be the CPU `relax` binary, slow and awkward to call every step. The Wave 10 plan also excludes Rosetta.
- tmol 0.2.0 is already our physics stack (Waves 2-9, `scripts/design/n624_glyco_physics.py`), GPU-based, and has a glycan path (`prepare_ligands=True`).

## Measured cost (100-residue AF3 complex, 2x50 aa, warm persistent worker, GPU shared with other users' jobs)
| Scope | relax time | Result |
|---|---|---|
| `all`, 1 repeat | about 13 s | tmol energy +66 -> -237 (block-pair sum, relative use only), CA shift about 0.47 A |
| `all`, 2 repeats | about 26 s (cold run) | -237, CA shift 0.55 A |
| `shell`, 1 repeat | about 3 s | +66 -> +3.6, CA shift about 1e-4 A (backbone fixed) |

An AF3 prediction takes about 4 s per state, so `all` costs roughly 3x a prediction and `shell` about 0.8x. The worker process and the tmol context are cached between calls (first call about 17 s extra for the build).

## Known limits / open items
- Not yet tested on glycosylated states (earlier pitfall: unrelaxed A3G3F GAL triggered a tmol `C1` error in `n624_glyco_physics`); the worker builds the context with `prepare_ligands=True` when hetero residues are present, but this path is untested here.
- Energies are tmol block-pair sums, not calibrated kcal/mol: use only for before/after deltas or rankings.
- Only heavy atoms present in the AF3 CIF are written back (atom names, order and chain ids unchanged).
- Relax runs serially in one worker; pipelining it with the next AF3 prediction is a possible speed-up, not implemented.
- The 3-step real test inspected saved CIFs only indirectly (energy probe); relaxed work files are deleted after each step.

## Trajectory (always on, not related to --fastrelax)
`af3_hall` always writes a structure trajectory, like AFhall (AF2 MCMC) writes one PDB per accepted step: `<run>/trajectory/step_NNNN_acc_<state>.cif` for every state and every accepted step (step 0 = initial structure; relaxed CIFs when `--fastrelax` is on). `save_trajectory=all` (CLI `--save-trajectory all`) additionally keeps rejected candidates as `step_NNNN_rej_<state>.cif`. It cannot be disabled. Each accepted row of `steps.jsonl` lists its files under `traj_cifs`. (Before 2026-11-26 only the glyco state was saved, via `save_accepted_cifs`, so plain `AB+` runs had no trajectory.)
