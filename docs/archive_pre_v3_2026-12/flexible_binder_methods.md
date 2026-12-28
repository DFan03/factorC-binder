# Binder design to flexible loops: methods, v2 (reading document)

Written 2026-11-20. Replaces v1. Source tags: [fN] = survey file N in `reference/literature/flex_survey/`; [V] = re-checked by me on 2026-11-20 against the primary page (details in SYNTHESIS_NOTES.md). Depth tags: FT full text, AB abstract, SN snippet, RD README/docs. Where I give no [V], the claim rests on the survey file only.
Scope: stage 1 = bare-target prediction and binders that bind ONLY when the Asn is NOT glycosylated. Glycoform-specific design is later.

## 1. Bottom line
1. No published wet-lab proof exists for de novo binders to a short (5-15 aa) loop inside a folded domain. Everything below is extrapolation from IDR/peptide work [f3 FT, f14 FT].
2. N624 is predicted reproducibly (local RMSD <=0.65 A, patch pLDDT 80-93): treat it as an ordinary fixed target. Default: BoltzGen with the patch as binding site, then consensus filter.
3. N523 is predicted bimodally (3-9 A between predictors, pLDDT ~30 vs ~85): do not pick one structure. Default: run the generators once per predicted state (CTLD-bare state and "open" state), cross-score every design on all states.
4. N767 in the ZYMOGEN (the only form we design against, user decision 2026-11-20: binder reads glycosylation of freshly produced enzyme, before endotoxin activation) is well defined: full-length models agree within ~1.7 A and match UniProt within 1.8 A; only isolated S1 with Boltz-2 is an outlier (~9 A). Default: fixed target on the full-length zymogen model, check on Sushi5-S1/S1 models. The activated form is out of scope.
5. Nothing published does "bind only when Asn is unglycosylated". Plan: delta-scoring (bare vs glycan-grafted), few designs, and expect most to bind both states; yeast/BLI counter-selection is the real filter [f14 FT].

Default per site (zymogen only): N624 BoltzGen fixed; N523 BoltzGen free-loop per predicted state (+ RFD3 as second generator); N767 BoltzGen fixed on the full-length zymogen model + a free-loop arm as check.

## 2. Per-site decision table
Prediction facts: `results/predictions_site_confidence.tsv`, `figures/predictions/heatmaps/hotspot_N*.tsv`. A binder contacts a 3D patch (<=10 A), not one residue.

| Site | Route | Science pro | Science con | Efficiency pro | Efficiency con | Pick |
|---|---|---|---|---|---|---|
| N624 | Fixed target, standard generators (BoltzGen / RFD3 / PXDesign / BindCraft) | Structure reproducible across 3 predictors; most validated route (BoltzGen 6/9 novel targets nM [f1,f3,f10 AB/SN]) | Hit rates are per-design/per-target and defined differently (see sec. 6) | Cheapest, many tools, one run | Gives no Asn-state selectivity by itself | **Yes** |
| N624 | Flexible/ensemble | None needed | Adds noise to a well-defined site | none | More compute | No |
| N523 | Fixed on one predicted state | Simple | Picks 1 of 2 disagreeing models; BindCraft #375: high confidence can come from target deformation [f12 RD] | Cheap | High risk of binders to a state that does not exist | No, only as one arm |
| N523 | Free loop (BoltzGen `visibility: 0`) per state, cross-scored | Lets generator co-fold the loop; closest to IDR precedent [f10 RD, f3 FT] | Soft only: `binding_types` is soft (issue #96), refolding drops conditioning (#153) [f10]; no loop-in-domain wet-lab | One YAML per state, ~50-design dry run, then 10k-60k | 2+ states multiply compute; GPU time per state | **Yes** |
| N523 | RFdiffusion-IDP (Liu) | Only peer-reviewed flexible-target diffusion; wet lab on 40+ IDR targets [f3 FT, f11 FT] | Targets are disordered chains, not loops anchored to a domain; folded-domain context not in training | Checkpoints public [V Zenodo CC-BY-4.0, 2 files, 967 MB] | Old RFdiffusion1 stack, own env | Second generator |
| N523 | Multi-state co-design (Chamaileon, BAGEL) | State-aware by design [f13 RD/AB] | Loop-level untested; AF2-Multimer evaluator only; in silico [f13, f9] | Apache-2.0 code [V] | CUDA-12 JAX; weights licence unstated [V] | Watch only |
| N767 | Fixed on full-length zymogen model | Zymogen models agree across 3 tools (~1.7 A) and with UniProt (1.8 A); zymogen is the intended target (no endotoxin, user decision) | Isolated S1 (Boltz-2) differs, so check on those | Cheap | Misses S1-alone alternative | **Yes** |
| N767 | Free loop on S1 / Sushi5-S1 models | Covers the uncertain state; Boltz-2 outlier tested | Same unproven-route issue as N523 | Same as N523 | Doubles the work | Check arm |

## 3. Tools (open source, usable on our box)
Server: A100-80GB, CUDA <=12.8, Ubuntu 20.04 (glibc 2.31), no admin, weights via hf-mirror. "Licence" = verified [V] or unverified.

| Tool | What it does for us | Evidence | Licence | Install risk | Open |
|---|---|---|---|---|---|
| BoltzGen | Generator; free loop via `structure_groups` visibility 0; `binding_types` soft [V, f10] | Wet-lab on novel targets incl. IDR (NPM1); no loop-in-domain [f10, f3] | Code MIT [V]; weights unstated [V] | Pin `boltzgen==0.3.2`: current README wants CUDA-13 driver for ESMFold2 [V, f10]; ~6 GB + 33 GB ESMFold2 [V] | Y (code) |
| RFdiffusion3 (Foundry) | Generator; fixed atoms/hotspots, unfixed loop atoms [f11 RD] | In silico for our use; wet-lab elsewhere [f1,f6] | BSD-3 incl. weights per f1,f6,f11, but a HF mirror says CC-BY-NC-SA [f9]; my fetch of LICENSE.md failed [V: unconfirmed] | `pip install rc-foundry`; CUDA req. not stated on README [V] | Y |
| RFdiffusion1 + IDP checkpoints | Flexible-target diffusion, target conformation free [f3,f11] | Wet-lab, Nature 2025 [f3 FT, f11 FT] | Weights CC-BY-4.0 [V]; code licence not rechecked | Old env, ~1 GB weights | Y |
| BindCraft v1 | Hallucination; target template side-chain removal to raise flexibility [V]; `_flexible`/`_hardtarget` [f12 RD] | Wet-lab, many targets; not for disordered targets (maintainer) [f12] | MIT [V]; PyRosetta needs paid licence for commercial use [V] | AF2 weights 5.3 GB; >=32 GB GPU [V]; CUDA set by user | Y (PyRosetta no) |
| PXDesign | Generator + Protenix filter; cropping, hotspots [f13 RD] | Self-reported 17-82% on 6/7 or 20-73% on 5/6 targets (version-dependent) [f9,f13] | Apache-2.0 code; weights terms unstated [f13] | Auto-download | Y |
| ipSAE | Interface score that ignores low-confidence regions; filter, not affinity [f14 AB, V] | Meta-analysis 1.4x average precision [f14 AB only, V: bioRxiv 403] | MIT [V] | numpy only. README lists AF2/AF3/Boltz-1 inputs only, not Boltz-2/Chai [V]; adapters needed | Y |
| Chai-1 | Co-folding; documented Asn-glycan covalent restraint [f14 RD] | In silico | Apache-2.0 code+weights [f14] | Python env | Y |
| Boltz-2 / AF3 (/opt/soft) | Predictors for consensus [project] | In silico | Boltz-2 and AF3 terms unread [f14] | AF3 in /opt/soft read-only | Check |
| Caliby | Sequence design robust to ensembles; ensembles via Protpardelle-1c [f13 RD] | None for loops | Apache-2.0 [f13] | HF auto-download | Y |
| Re-Glyco / GlycoShape | Graft glycan conformers, count clashes [f14 FT] | 93% agreement on 739 PDB structures [f14 FT] | AGPL-3.0 code; data CC BY-NC-ND [f14] | CPU only | Y with caveats |
| SwitchCraft | Anti-binding loss through Boltz-1 [f14 AB/RD] | In silico only (12/465) | MIT [f14 RD] | Boltz-1 env | Y |
| BackFlip / FliPS | Per-residue flexibility screen (r=0.80) [f4,f13] | In silico | Unstated [f13] | Wget weights | Check |
| BAGEL | Monte-Carlo over sequence, folding model as oracle; IDR epitopes [f13] | In silico + MD [f13 AB] | MIT per PyPI [f13] | pip | Y |

Closed, excluded from table: AF3 as a service, BindCraft2 (source-available, hosting-restricted, not OSI; internal use ok, I read the licence text [V], f9 saying MIT is wrong), FreeBindCraft (Elastic-2.0, needs CUDA 12.9 [f12]), Proteina-Complexa (NVIDIA Open Model License; Ubuntu 22.04+ vs our 20.04 [f11,f14]; NGC card says not for flexible targets [f3,f11]), RFD4-Proteina (BSD-3 but CUDA-13 driver; self-reported only [f11]), AlloGen/GuideFlip/FlexEvo/DynamicMPNN/Wu logos (no code located [f9,f13,f14]), ODesign (licence unclear [f13]).

## 4. Workflow
| Step | Do | Guards against |
|---|---|---|
| 0 Targets | Per site, take every predicted state (AF3, Chai-1, Boltz-2 models of bare target) as separate targets; N624 one state | Designing to a state that is a predictor artefact |
| 1 Generate | Dry run ~50 designs, then 10k-60k per state with BoltzGen; RFD3 as second generator at N523/N767 [f10] | Generator-specific bias, single-tool failure; BoltzGen collapse at binder length 73-76 [f10] |
| 2 Filter | Refold with >=2 predictors not used to generate; ipSAE + ipTM + pAE; require pass on >1 state at N523 [f5,f14] | Self-consistency hallucination; ProtDBench: no verifier dominates [V SN] so use consensus as ranking, not hard AND (it keeps few true binders) [f5 AB] |
| 3 Asn/glycan check | Require contact with the Asn side chain or the volume a glycan would occupy; graft GlcNAc2Man3 conformers (Re-Glyco) and require clash with the binder (a clash is wanted here); Chai-1 with Asn-glycan restraint as second model; use the MS reference glycoforms [f14 FT, CLAUDE.md] | Binders to a face next to the Asn that bind regardless of glycan; AF3 confidence does not report glycan errors [f14 FT] |
| 4 Rank | Delta score: good on bare, poor on glycosylated (pMHC delta pAE recipe, thresholds only a starting range) [f14 FT]; cluster for diversity | Over-trusting one number; metric weakly tied to affinity [f14 SN] |
| 5 Order | 20-50 designs per site with at least 1 per state; yeast counter-selection or BLI on PNGase-F treated vs untreated protein [f14 FT/SN] | Everything in silico being wrong |

## 5. Unglycosylated-only requirement (from f14)
- No published de novo binder to an unmodified Asn only, and no glycoform-specific de novo binder [f14 FT]. Nearest: RFD2-MI phosphotyrosine binders (hit rate often <0.1%, many bound both forms; AB/FT) and pMHC specificity design (specific binders for all 10 pMHC targets on yeast) [f14 FT].
- Our case is arguably easier to frame: the glycan sterically excludes the binder if the binder buries the Asn face. Unproven.
- In-silico: delta pAE_interaction between on- and off-state complexes; ipSAE difference; Re-Glyco clash status; ProteinMPNN log-prob vs Asn-to-Ala [f14 FT]. AlloGen (state margin) is validated on one target only, integrin was at chance [f14 FT]; code is on HF per model card, unverified.
- Boltz covalent bonds: documented for CCD ligands/canonical residues only; glycan support unconfirmed [f14 RD]. Chai-1 is the documented route.
- Controls: PNGase-F deglycosylation de-masks epitopes (PD-L1 example) [f14 FT]; MS Asn-to-Asp occupancy as ground truth [f14 SN]; this project's MS report is the reference standard. N-to-Q mutant controls: no source found [f14].
- A grafted-glycan clash filter removes only a minority of non-binders (20% in one set) so it is one-sided [f14 AB].

## 6. Honest gaps and disagreements
**Gaps**
- No wet-lab proof for short loops in folded domains; best analogues are IDR/peptide targets (Liu Nature, Wu Science: 39 of 43 targets, 34 at 100 pM-100 nM [V SN]).
- Confidence metrics are poorly calibrated: ipSAE thresholds 0.61/0.70 come from a third-party skill page; ipTM weakly correlates with KD (Adaptyv EGFR, SN) [f5,f14]. No threshold in the ipSAE README [V].
- Predictor disagreement at N523 is itself the main uncertainty; Mac1 co-folding failed to recapitulate loop opening [f4]. Loop models: AF2 loop RMSD 0.33 A (<10 res) vs 2.04 A (>20 res) [f4].
- Single-agent claims not cross-verified: most of f6, f9, f13 (small fetch model summaries), all of f14 (single reader).
- Blocked, not retried: Mosaic/Nipah write-up [f5]; CreoPep arXiv 2505.02887 [f7]; arXiv 2510.13127 [f8]; arXiv 2610.33195 epitope excision [f9,f2]; PTM/glycan binder searches, three of them [f1,f14]; bioRxiv full text 403 (also ipSAE preprint in my check [V]); PMC reCAPTCHA; OpenReview PDFs; some GitHub API 403s; Structure/Nature/Cell/CSBJ review full texts [f13].

**Disagreements between files (not smoothed)**
- BoltzGen NPM1 IDR: 1 of 5 tested localised [f10]; 3 of 10 enriched, BLI 2 of 3 [f8]; top 5, 1 localised [f3].
- RagA:RagC peptides: 14/28 [f3] vs 14/24 [f10].
- BoltzGen novel-target hit rate: 6/9 nM [f1,f3,f10]; "50% for proteins" [f5]; Nipah 6/182 vs Mosaic 8/9 [f5, third-party]; 2/288 [f11]. Per-design vs per-target definitions differ.
- Complexa wet lab: none in arXiv excerpt [f1]; 115/127 (91%) vs 86 [f11]; 40-50% secondary [f3]. Unresolved.
- RFdiffusion-IDP weights: public [f3,f11, V confirmed on Zenodo] vs not found [f4,f5,f6]. Resolved for weights; code licence unchecked. VP48: 2/95 preprint [f3] vs 1/95 Nature [f11]; G3BP1 5/78 Nature vs 40/95 refined preprint [f11,f14].
- RFD3 weights licence: BSD-3 [f1,f6,f11] vs CC-BY-NC-SA on a mirror [f9]; I could not read LICENSE.md [V]. Check before use.
- PXDesign hit rates 17-82% (6/7) vs 20-73% (5/6) [f9,f13].
- BindCraft2 licence: source-available [f12, V confirmed] vs MIT [f9, wrong].
- ipSAE: 1.4x average precision [f14 AB] vs 0.587 vs 0.577 gap [f5 SN]; AUROC 0.761 [f9].
- Anthropic/Adaptyv campaign: 354/1320 vs 1,440 designs [f5,f13].
- `_flexible` BindCraft setting: described in wiki [f12]; the main README has only template side-chain removal [V].

## 7. Open decisions for you (default applies if no answer)
1. ~~N767 form~~ Resolved by the user (2026-11-20): zymogen (not-activated) only; the activated form is out of scope.
2. N523: accept running 2 predicted states (compute doubled)? Default: yes.
3. Licence stance: allow tools with unstated weights terms (BoltzGen weights) and AGPL/CC-NC pieces (Re-Glyco)? Default: yes for internal research.
4. Wet-lab budget per site (default 20-50 designs, yeast counter-selection or BLI)?
5. Is ESMFold2/CUDA-13 BoltzGen refolding acceptable to skip (pin 0.3.2, refold with Boltz-2/Chai-1)? Default: yes.
