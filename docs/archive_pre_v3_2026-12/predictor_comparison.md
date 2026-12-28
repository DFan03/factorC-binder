# Predictor comparison for de novo binder checks (2026-11-20)
Verified (V) = read from full text/abstract this session. Unverified (U) = from memory, source paywalled/blocked; check before citing.
bioRxiv full texts (Chai-1, Boltz-2, Overath) returned HTTP 403 (Cloudflare) from <WORKSTATION>: only abstracts via api.biorxiv.org were readable.

## Fast route chosen: AF2 via ColabDesign binder protocol (target template, binder single sequence)
- BindCraft final filter uses exactly this: "AF2 monomer model, three recycles, two template-based models (1,2), single sequence mode" (V, Pacesa et al., Nature 2025, doi 10.1038/s41586-025-09429-6, Methods). Its authors note single-seq AF2 filtering "may exclude prospective high-affinity binders" (V, same paper, Discussion).
- AF2 initial guess (Bennett et al., Nat Commun 2023, doi 10.1038/s41467-023-38328-5): AF2 filter ~30 GPU-s per design, ~2.3% of Rosetta designs pass; pAE_interaction<10 raises design success "nearly 10-fold" (V, abstract/text; GPU type not stated in text read).
- pAE_interaction "extremely effective" at picking confirmed binders on 5 Cao et al. datasets (IL7Ra, TrkA, FGFR2, InsulinR, PDGFR) (V, same paper, Fig 1e).

## General predictors (protein-protein / antibody / ligand)
| Claim | Number | Source | Status |
|---|---|---|---|
| AF3 vs AF-Multimer v2.3, protein-protein DockQ>0.23 | "increased" (P=1.8e-18); exact % only in Fig 1c | Abramson 2024, Nature, doi 10.1038/s41586-024-07487-w | V text, % not found |
| AF3 antibody-protein, ranked over 1000 seeds | "marked improvement" over AF-M 2.3; % in Fig 1c | same | V text, % not found |
| AF3 PoseBusters v1 (ligand RMSD<2A) | ~76% (stated in AF3 paper figures) | same | U |
| Chai-1 PoseBusters | ~77% vs AF3 ~76% | Chai-1 report, doi 10.1101/2024.10.10.615955 | U (abstract says only "state-of-the-art") |
| Chai-1 single-sequence (no MSA) | "preserving most of its performance" | Chai-1 abstract | V, number not found |
| Chai-1 protein-protein DockQ vs AF-Multimer | not found | - | not found |
| Boltz-2 vs AF3/Chai-1/Boltz-1 protein-protein DockQ, antibody-antigen | not found (abstract covers affinity: "approach FEP", ">=1000x faster than FEP") | Boltz-2, doi 10.1101/2025.06.14.659707 | V abstract only |
| Boltz-1 "approaches AF3 accuracy" | qualitative | Boltz README | V |

## Which confidence separates true binders (binder-design filtering)
- Overath et al. meta-analysis, 3,766 binders / 15 targets, re-predicted with AF2 initial guess, ColabFold, AF3, Boltz-1: AF3 ipSAE "1.4-fold increase in average precision vs ipAE"; ipSAE beats ipAE and ipTM; adding Rosetta dG/dSASA and shape complementarity helps; linear models on few AF3 features generalise (V, abstract, doi 10.1101/2025.08.14.670059). Per-predictor AUC/AP table, runtime: not found (full text blocked).
- BindCraft: AF2 i_pTM discriminated on-target from off-target immunoglobulin-like receptors (V, Ext Data Fig 2h text). Experimental success 10-100% across 12 targets (V).
- BindCraft compute: GPU-hours per 100 passing designs shown in Ext Data Fig 1c; numbers not found in text.
- Adaptyv Bio binder competitions (which predictor's score best separates binders): not found (no open full text located).
- Runtime per complex: AF2 ~5 GPU-s monomer, ~30 GPU-s for the AF2 filter per design (V, Bennett 2023, hardware unstated); Chai-1/Boltz-2/AF3 per complex: not found. Our own AF2 timing: see docs/install_briefs/af2.result.md.

## Reading for the plan
- Use AF2 (ColabDesign) as the fast gate, Chai-1 / Boltz-2 as slower cross-check; compute ipSAE (not only ipTM/ipAE) from the saved PAE of every predictor, since ipSAE is the best single metric in the only large meta-analysis located (V, abstract).
- Caveat: AF2 initial guess and template-assisted prediction are biased toward the design; single-sequence AF2 gives false negatives (BindCraft authors).
