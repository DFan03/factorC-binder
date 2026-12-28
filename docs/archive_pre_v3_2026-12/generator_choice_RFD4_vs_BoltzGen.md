# Why RFD4-Proteina is the binder generator (vs BoltzGen)

Decision (user, 2026-11-20): from now on binder backbones are generated with **RFD4-Proteina**. BoltzGen is dropped as generator. This note records the test behind the decision and what it does and does not show.

## Test
- Target: Factor C Sushi4 (UniProt P28175, residues 574-636, Chai-1 `Sushi4_bare` model, proenzyme), epitope around N624: residues 574, 575, 598, 599, 622-628 (hotspots). Bare target, no glycans (stage 1).
- 100 designs per generator, same target, same epitope, binder length 60-100, tool default sampling settings (no tuning of either tool).
- Filter 1 on the raw generated structure, before any MPNN/refold (same checks for both):
  - **Fold (proxies):** tmol binder-alone energy per residue < 0, Rg ratio <= 1.5, bond lengths, chirality, clash, secondary-structure content >= 0.40.
  - **Bind:** N624 side chain contacted (>= 1 binder residue within 4.5 A) and tmol 10 A N624-vs-binder interaction energy < 0.
- Run 2026-11-20 (UTC). Raw per-design table: `results/N624_pipeline/filter1_N624.tsv`; funnel text: `results/N624_pipeline/filter1_funnel.txt`.

## Result (100 generated per arm)
| Check | RFD4 | BoltzGen |
|---|---|---|
| binder-alone energy/res < 0 | 100 | 74 |
| Rg ratio <= 1.5 | 100 | 100 |
| bond length / chirality | 99 / 100 | 100 / 100 |
| clash | 65 | 12 |
| SSE >= 0.40 | 83 | 50 |
| **pass fold** | **54** | **10** |
| N624 side chain contacted | 90 | 69 |
| N624 tmol energy < 0 | 60 | 36 |
| **pass bind** | **52** | **23** |
| **pass both** | **29** | **3** |

N624 energy (raw backbone, tmol units): RFD4 min -8.7, median -0.4; BoltzGen min -4.2, median +0.06. Median binder-alone energy per residue: RFD4 -3.15, BoltzGen -0.93.

## Reading
RFD4 gave about ten times more designs that are both physically sane and in contact with N624 (29 vs 3 of 100). BoltzGen's main losses were clashes (88 of 100 fail) and secondary structure (50 fail).

## Limits (read before quoting this)
- **BoltzGen result is partial.** Its pipeline has six steps (design, inverse folding, folding, design folding, analysis, filtering). All four shards were still in step 3 after the 5 minutes allowed, so they were stopped. Its numbers come from steps 1-2 (backbone + inverse-folded sequence). Its own refold, `design_ptm` and filtering never ran, so it was not judged by its own quality scores.
- **Proxies only at this stage.** Neither generator has pTM/pLDDT in this comparison (RFD4 ran with metrics off). The real foldability test (refold pTM/pLDDT) comes after MPNN and is not part of this table.
- **One target, one site, one run, default settings.** Not a general benchmark. The user's prior expectation was that RFD4 would be better; the test agrees, but a different target or tuned settings could change the gap.
- BoltzGen needed `--use_kernels false` here (cuequivariance import failed with the installed torch), and has no seed flag.
- BoltzGen sequences were not restricted for Cys/Pro in the first run; the rerun used `--inverse_fold_avoid CP` (see project rule: no Cys, no Pro in designs).

## Consequence
Next steps use RFD4 only: ProteinMPNN (Cys/Pro omitted) on filter-1 survivors, refold with one predictor, same filter again, tmol relax and ipSAE. BoltzGen stays installed (MIT licence) but is unused; it could be revisited with its full six-step run.
