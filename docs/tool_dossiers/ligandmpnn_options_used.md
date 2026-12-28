# LigandMPNN / ProteinMPNN options used for negative-control binders

Tool: <DATA_ROOT>/pd/tools/LigandMPNN/run.py (argparse lines below are in that file). Script: scripts/design/make_controls.py (mpnn_cmd).
All values are [SUGGESTION] for human review. Call pattern copied from scripts/design/big/big_down.py step_mpnn (flock -s GPU lock, taskset, cwd = repo).

| Option | Value used [SUGGESTION] | Source (run.py) | Why |
|---|---|---|---|
| --model_type | protein_mpnn (vanilla) | :683 | brief: vanilla model |
| --checkpoint_protein_mpnn | .../ligandmpnn_model_params/proteinmpnn_v_48_020.pt | :694 | brief |
| --pdb_path | binder alone (chain B only, target removed) | :733 | no target contacts to optimise |
| --redesigned_residues | "B<i> ..." = interface positions (heavy atom <= 5.0 A of target in the relaxed complex); all others stay fixed | :756 | only the interface changes |
| --omit_AA | CP (global) | :788 | hard rule: no Cys, no Pro |
| --omit_AA_per_residue | json {"B12": "<orig aa>WFYM"} per interface position | :794 (format at :232-243) | forbid the original aa; omit typical hotspot chemistry W/F/Y/M (`--omit_hot WFYM`, default, first pass). Second pass only for picks with no fold-ok candidate: `--omit_hot ""` (json then holds only the original aa), status `ok_relaxed_omit` |
| --temperature | 0.1 | :858 | brief |
| --number_of_batches x --batch_size | N = 16 (full run; 8 in dry/sanity runs) x 1 | :852, :846 | N sequences per pick |
| --seed | zlib.crc32(name) % 100000 (explicit, per pick) | :840 | reproducible |
| --bias_AA | not set (default empty) | :769 | C/P handled by omit_AA |
| --save_stats, side-chain packing, ligand context | defaults (off) | :864 | not needed |

Output: <out_folder>/seqs/<pdb name>.fa; first record = input sequence (skipped), then N designed records.

No target complex is predicted anywhere: candidates are judged only by AF3 monomer fold (pLDDT >= 80, CA RMSD <= 2.0 A to the parent relaxed binder; RMSD to the parent AF3 monomer reported alongside). Binding is assumed absent (user decision).
