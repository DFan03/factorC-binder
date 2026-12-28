# Scientific Specification: N624 Stage-2 Glycosylated-Site Binder Pipeline (`N624-G01`)

**Decision (1 line):** **Run a wet-lab-hit-rate-first 3-arm overnight benchmark (`75%` `RFD3 rc-foundry==0.2.0`, `12.5%` `RFD4-Proteina` probe, `12.5%` `BoltzGen v0.3.2` probe) across `ReGlyco` `{A3G0F, A4G2F}` stem conformers (`STEM_NOFUC` vs `STEM_FUC`) and profile survivors across `{A1G0F, A3G0F, A4G2F}`, retaining BOTH glycoform-selective and multi-glycoform binders that bury `>= 120 Å^2` of glycan surface, stay weak/absent on bare `N624`, clear `N523`/`N767` off-site decoys, and pass intact `His6`-tag validation.**

- **Author:** `Pt · Platinum` (reconciled with Independent Red-Team Critic `d991de1e`)
- **Date (UTC):** `2026-11-24 UTC`
- **Linked `TASK.md` Questions:** `Q2` (glycan-aware modeling), `Q5` (specificity controls), `Q7` (Stage-2 glycan binders)
- **Grounded Evidence (Cycle-0 Local Digests & Dossiers):** `reference/literature/papers/rfd4_glycan_binder_digest.md`, `reference/literature/papers/rfd3_boltzgen_glycan_digest.md`, `reference/literature/papers/glycan_binder_sota_sweep_2026.md`, `docs/tool_dossiers/rfd3_boltzgen_glycan_dossier.md`, `docs/tool_dossiers/rfd4_proteina.md`, `docs/tool_dossiers/rfd4_glycan_scout.md`, `docs/tool_dossiers/reglyco_glycoshape.md`

---

## Pre-Run Governance & Licence Sign-Off Box (Cleared 2026-11-24 UTC)
- [x] **`AlphaFold 3 v3.0.1` (`WEIGHTS_TERMS_OF_USE.md`):** AF3 weights carry a non-commercial restriction; orthogonal cross-oracles `Boltz-2 v2.2.1` (MIT) and `Chai-1 v0.6.1` (Apache-2.0) provide commercial-clean confirmation for all finalists. Approved (`2026-11-24 UTC`) for internal benchmark & dry-test loop.
- [x] **`RFD3` (`rc-foundry==0.2.0`):** Code is BSD-3-Clause; `rfd3_latest.ckpt` has no standalone weights licence file on the foundry release. Pin 40-char `production` SHA before install. Approved (`2026-11-24 UTC`) for equal head-to-head dry-test loop.
- [x] **`ReGlyco v0.2.3`:** Code is `AGPL-3.0-only` (+ separate commercial licence option); conformer data strictly uses **Level-1 `GlycoShape` (`CC BY 4.0`) only** (never Level-2 `CC BY-NC-ND`).
- [x] **`hbplus` Binary Absent on `work`:** `Arm B (RFD3)` runs cleanly in `select_hotspots` + `select_buried`/`select_exposed` (`CFG=2.0`) mode without `select_hbond_*` conditioning (logged explicitly in lineage TSVs).
- [x] **2026-11-24 UTC User Dry-Test Loop Sign-Off:** User approved the plan & benchmark terms (`2026-11-24 UTC`), authorizing an automated 2-hour dry-test loop with equal head-to-head weight for `RFD3` vs `RFD4` (`40` BBs each) and light `BoltzGen` probe (`10` BBs) before any larger full-scale Cycle-1 production run.

---

## 0. Phase 0 Live SOTA Tool Selection & Provenance
- **User Objective Constraint:** Multi-glycoform binding across N624 glycoforms is **explicitly desirable** (do NOT filter out multi-glycoform binders); mandatory selectivity requirement = strong binding to glycosylated N624 + weak/absent binding to bare unglycosylated N624 + no off-site `N523`/`N767` lectin cross-reactivity + intact Factor C compatibility.
- **Target Trio (`{A1G0F, A3G0F, A4G2F}`):** Spans mono-antennary exposed-Man (`A1G0F`), tri-antennary GlcNAc crown (`A3G0F`), and tetra-antennary di-galactosylated (`A4G2F`) topologies using public Oxford compositions only.

| Pipeline Stage | Installed Baseline (`work`) | Selected Arms / SOTA Additions | Rationale & Caveat Guarded | Dossier / Check |
|---|---|---|---|---|
| **Backbone Generation** | `RFD4-Proteina v0.0.3` (`bc004fe`), `BoltzGen v0.3.2` (`31d9d9b`) | **Arm B (`~75%`):** `RFD3` (`rc-foundry==0.2.0`); **Arm A (`~12.5%`):** `RFD4` probe; **Arm C (`~12.5%`):** `BoltzGen` probe | Prioritizes `RFD3` atom-level hotspots + burial conditioning (`CFG=2.0`, `hbplus` absent on `work`); keeps `RFD4` & `BoltzGen` (`73–76 aa` ubiquitin ban, `R4–R5` unrestricted) as calibrated probes | `rfd4_glycan_scout.md`, `rfd3_boltzgen_glycan_dossier.md` |
| **Sequence Design** | `LigandMPNN` (`26ec57a`), `BoltzIF` (in `BoltzGen`) | **Track S2 (`LigandMPNN <=6 Å` pocket -> `SolubleMPNN >6 Å` exterior)** A/B vs **Track S1 (`LigandMPNN-Full`)** vs `RFD4-*` native (`0 Cys`) vs `BoltzIF` | Tests soluble-exterior rescue (`Track S2`) + Cycle-2 2-round iterative `LigandMPNN <-> AF3` (`Butcher 2025`) vs co-design (`Didi 2026`) | `ligandmpnn_options_used.md`, `rfd3_boltzgen_glycan_dossier.md` |
| **Refold Oracles** | `AF3 v3.0.1`, `Boltz-2 v2.2.1`, `Chai-1 v0.6.1` | Primary: `AF3` (`CCD+bondedAtomPairs`, `3` seeds on Cycle-2 finalists); Cross-oracle: `Boltz-2` (`constraints: bond`) + `Chai-1` (`>glycan\|` + `covalent`) | Eliminates `AF3` SMILES `85.8%` stereochemical error rate (`Luthfi 2026`), `AF2` cavity false rejections (`Lunn-Halbert 2026`), and single-oracle hallucinations (`Canner 2025`) | `docs/tools.md` |
| **Glycan Physics & Scorers** | `ReGlyco v0.2.3` (`GlySys`), `ipSAE` | Upstream `ReGlyco` MD clash filter (`>= 0.70` clash-free frames) + Biotite `ΔRASA` (`>= 120 Å^2`) / `CH–π` / D–H–A `glycan_hbonds` / `unsat_polars` + `ipSAE` + `Luthfi 2026` ring/anomeric-O audit | Avoids `tmol` branched-sugar crash risk; enforces `ASN:CG–ND2–C1` `110°–130°` (`Sundar 2026`), pyranose pucker/anomeric-O checks (`Luthfi 2026`), and `N523`/`N767` off-site counter-screens (`Didi 2026 Design 15`) | `reglyco_glycoshape.md`, `glycan_binder_sota_sweep_2026.md` |

---

## 1. Hypothesis & Experimental Framing (`H1–H4`)
- **Unit of Independence (`methods-referee`):** `parent_backbone_id` (nested MPNN sequences on one backbone are technical replicates; report both design counts and distinct passing backbones across all 3 arms, including 0-hit arms).
- **Pre-Declared Testable Hypotheses:**
  - **H1 (Generator Architecture):** Atom-level hotspot + burial conditioning in **Arm B (`RFD3`, `75%` budget)** will yield a higher rate of glycan-dependent (`delta_ipTM >= 0.30, bare_ipSAE <= 0.25`) designs than **Arm A (`RFD4` probe)** or **Arm C (`BoltzGen` probe)**.
  - **H2 (Stem Fucosylation & Conformer Modeling):** Comparing `50/50` `STEM_NOFUC` vs `STEM_FUC` across `4` `ReGlyco` MD conformers (`2×A3G0F` + `2×A4G2F`) and shifting `ReGlyco` MD clash filtering (`>= 0.70` clash-free frames) upstream before Oracle 3 identifies whether core fucose (`R_FUC`) anchors high-affinity pockets without causing pan-fucose `N523`/`N767` cross-reactivity.
  - **H3 (Sequence Optimization Mode):** Hybrid **Track S2** (`LigandMPNN <=6 Å` pocket -> `SolubleMPNN >6 Å` exterior) + Cycle-2 2-round iterative `LigandMPNN <-> AF3` resampling (`Butcher 2025`) outperforms one-shot `Track S1` (`LigandMPNN-Full`) on monomer foldability (`mono_plddt >= 80`), `HydroPatch <= 2`, and polar sugar H-bond density (`glycan_hbonds_35 >= 3`, `unsat_buried_stem_polars <= 1`).
  - **H4 (Hotspot Calibration for Glycan-Dependence + Breadth):** Weighting hotspots onto the `Man3GlcNAc2(Fuc)` stem + inner branch atoms while capping site anchors at **`2 <= sushi4_rim_residues <= 4`** (`6–18` heavy atoms; `N624` and bare floor `623, 626–628` excluded) achieves `glycan_delta_rasa >= 120.0 Å^2`, `delta_ipTM >= 0.30`, and `bare_ipSAE <= 0.25` while retaining both `multi_glyco_specific` (`2–3/3`) and `single_glyco_selective` (`1/3`) hits.

---

## 2. Target Input Prep, Covalent Glycan Trees & Hotspot Strategy
- **Dual-Context Target Rule (Preserving N624 Stage-1 Lesson):** Generate backbones on **`arm2` (`436–650`, `215 aa` CTLD+Neck+Sushi4+C-flank) + covalent glycan** (`222–227` target tokens, within `384`/`512` crop caps) to block `565–573` neck/CTLD clashes from inception (`14×` clash gain in Stage 1). Run primary Oracle-1/2 refolding on clean **`Sushi4` (`574–636`, `63 aa`) + covalent glycan** to avoid CTLD hydrophobic decoys, then verify intact **`arm2` + covalent glycan** competition and **`N523`/`N767` off-site decoys** in Oracle 5.
- **Exact CCD Trees & Covalent Linkages (`O1` pruned on every glycosidic link):**
  - **Shared Core (`5` non-fuc / `6` fuc residues):** `A:624 ASN:ND2 — R1(NAG):C1` (`β`), `R1:O4 — R2(NAG):C1` (`β1-4`), `[STEM_FUC only: R1:O6 — R_FUC(FUC):C1 (α1-6)]`, `R2:O4 — R3(BMA):C1` (`β1-4`), `R3:O3 — R4(MAN):C1` (`α1-3`), `R3:O6 — R5(MAN):C1` (`α1-6`).
  - **`A1G0F` (`7` sugars, Oracle 4 panel):** Core + `R4:O2 — R6(NAG):C1` (`β1-2`).
  - **`A3G0F` (`9` sugars, Cycle-1 `2` MD conformers):** Core + `R4:O2 — R6(NAG):C1`, `R4:O4 — R7(NAG):C1` (`MGAT4` canonical), `R5:O2 — R8(NAG):C1`.
  - **`A4G2F` (`12` sugars, Cycle-1 `2` MD conformers):** Core + `R4:O2 — R6(NAG):C1`, `R4:O4 — R7(NAG):C1`, `R5:O2 — R8(NAG):C1`, `R5:O6 — R9(NAG):C1`, plus `R6:O4 — R10(GAL):C1` & `R8:O4 — R11(GAL):C1`.
- **Clean Target Generation & Stereochemical Audit:** Graft `4` diverse `ReGlyco` Level-1 (`CC BY 4.0`) MD cluster conformers (`2×A3G0F`, `2×A4G2F`) onto `arm2` and `Sushi4`, relax/validate via `AF3` (`CCD+bondedAtomPairs`), and assert: (1) `ASN:CG–ND2–R1:C1` angle in `110°–130°` (`Sundar 2026`), (2) covalent bonds `1.35–1.55 Å`, (3) `0` ring pucker/anomeric-O/planarity distortions (`Luthfi 2026`), and (4) explicit `_struct_conn` `covale` records in mmCIF.
- **Specificity-First Hotspot & Burial Conditioning:**
  - **Sugar Hotspots (`STEM_NOFUC` vs `STEM_FUC`, `50/50` split):** `STEM_NOFUC` targets `R1/R2` acetamido `O7/N2` and `R3/R4/R5` (`BMA`/`MAN`) hydroxyls + inner `R6/R8` (`CFG=2.0` `select_buried`/`select_partially_buried` on `R1–R5`); `STEM_FUC` adds `R_FUC O2/O3/O4` (`RFD3` runs hotspot+RASA mode cleanly since `hbplus` is absent on `work`).
  - **Protein Site Anchor (`2 <= sushi4_rim_residues <= 4`, `6–18` heavy atoms):** Select `2–4` non-floor `Sushi4` rim residues adjacent to `N624` base (`598`/`622` rim edge) and **OMIT `N624` + the Stage-1 bare binding floor (`623, 626–628`)** (marked `not_binding` in `BoltzGen`).

---

## 3. Pipeline Arm Configurations & Chaperone Lineage Schema
- **Immutable Lineage Schema (Every Stage TSV):** `campaign_id`, `cycle`, `arm` (`B_rfd3` | `A_rfd4` | `C_boltzgen`), `target_glycoform` (`A1G0F` | `A3G0F` | `A4G2F`), `conformer_id`, `stem_mode` (`STEM_NOFUC` | `STEM_FUC`), `source_backbone` (`parent_backbone_id`), `sequence_track` (`track_s2_hybrid` | `track_s1_ligandmpnn` | `rfd4_raw` | `boltzif`), `design_id`, `binder_len`, `sequence`, `cys_cnt`, `pro_cnt`, `sequon_cnt`, `n_predicted_structures` + `.done_<stage>` markers.
- **Arm B (`RFD3`, `rc-foundry==0.2.0` — `240` BBs, `~75%` Cycle-1 GPU):** `60` BBs × `4` `ReGlyco` MD conformers (`2×A3G0F` + `2×A4G2F`), `50/50` `STEM_NOFUC` vs `STEM_FUC`, testing fixed vs co-diffused glycan; `dialect: 2` `.cif` (`_struct_conn`), `contig: "60-100,/0,<arm2_and_glycan>"`, `infer_ori_strategy: "hotspots"`, `select_hotspots` + `select_buried`/`select_exposed` (`CFG=2.0`, `hbplus` absent on `work`), `200` steps -> **Track S2** (`LigandMPNN <=6 Å` pocket -> `SolubleMPNN >6 Å` exterior) A/B vs **Track S1** (`LigandMPNN-Full`) (`0 C/P, Ala <= 25%, 0 N-X-S/T`). *(Contingency: if `rfd3_latest.ckpt` fails on `work`, reallocate GPU budget to Arms A + C.)*
- **Arm A (`RFD4-Proteina v0.0.3` Probe — `40` BBs, `~12.5%` Cycle-1 GPU):** `10` BBs/conformer (`input_as_annotated_cif=true`, `C_CRDGRP` on `arm2`, `C_CRD` on glycan, `C_SEQ` on `arm2`, `C_HOT` split, `60–100 aa`, `medium/front_loaded`), keeping `RFD4-*` native `0-Cys` + Hybrid **Track S2** tracks. *(Drop early if Dry Run yields `0` on-site hits.)*
- **Arm C (`BoltzGen v0.3.2` MIT Probe — `40` BBs, `~12.5%` Cycle-1 GPU):** `10` BBs/conformer, `--protocol protein-anything --use_kernels false --inverse_fold_avoid CP`, **lengths `60..72` or `77..100` aa (`73–76 aa` HARD-BANNED to prevent ubiquitin memorization)**, `not_binding` ONLY on distal `R6–R11` and bare floor `623, 626–628` (**keep inner `R4–R5` (`Man`) unrestricted** so the `BMA` pocket is not starved!) -> `BoltzIF` + **Track S2**. *(Drop early if `boltzgen check` or Dry-Run ring stereochemistry fails.)*

---

## 4. 5-Oracle Evaluation Protocol & Unbiased Ranking
- **Pre-Oracle Hygiene:** Verify `cys_cnt == 0` globally, `pro_cnt == 0` & `sequon_cnt == 0` (`Track S1/S2`/`BoltzIF`; `RFD4-*` logged separately), `ubiquitin_seq_id < 0.70`, `HydroPatch <= 2`, `net_charge` in `[-8, +8]`, and raw sugar bond integrity.
- **Oracle 1 — Positive Glycosylated `Sushi4` (`574–636`) AF3 (`CCD+bondedAtomPairs`, `modelSeeds=[1]`; `3` seeds on Cycle-2 finalists):** Compute `glyco_ipTM`, `glyco_ipSAE_total`, `glyco_ipSAE_glycan`, `glyco_core_rmsd`, `glycan_contacts_45`, `glycan_hbonds_35` (D–H–A geometry checked where H placed), `ch_pi_contacts`, `unsat_buried_stem_polars`, `glycan_delta_rasa` (Biotite `1.4 Å` probe), `sushi4_rim_residues` & `sushi4_rim_atoms`, and `glyco_stereo_ok` (`Luthfi 2026` anomeric-O/pucker + `Sundar 2026` `110°–130°` `ASN–C1`).
- **Oracle 2 — Hard Negative Bare Unglycosylated `Sushi4` (`574–636`) AF3 (`3` seeds on Cycle-2 finalists):** Compute `bare_ipTM`, `bare_ipSAE`, **`delta_ipTM = glyco_ipTM - bare_ipTM`**, and `delta_ipSAE`.
- **Upstream `ReGlyco` MD Ensemble Clash Check (Before Oracle 3):** Run `ReGlyco` (`GlycoShape` Level-1 conformer ensemble) on all Oracle-1+2 survivors and require `reglyco_clash_free_frac >= 0.70` before spending cross-oracle GPU compute.
- **Oracle 3 — Cross-Oracle Confirmation (`Boltz-2` `constraints: bond` + `Chai-1` `covalent`):** Verify `cross_glyco_ipTM`, `cross_core_rmsd`, `cross_delta_ipTM`, and `Luthfi 2026` anomeric-O/ring pucker checks on all co-folds.
- **Oracle 4 — Multi-Glycoform Breadth Profile (`{A1G0F, A3G0F, A4G2F}`):** Refold every Oracle-3 survivor across all `3` target glycoforms (`AF3`); **NO filtering out multi-glycoform hits** — tag `breadth_class = multi_glyco_specific (2–3/3)` vs `single_glyco_selective (1/3)`.
- **Oracle 5 — Monomer, Intact 994-aa Factor C, `arm2` CTLD Competition, Mandatory `N523`/`N767` Off-Site Decoys & Early `His6`-Tag Validation:** Compute `mono_plddt`, `mono_rmsd`, 4-model `intact_clash_ok`, `arm2_glyco_ipTM`, `arm2_glycan_contacts`, **mandatory glycosylated `N523`/`N767` off-site decoy checks**, and **early `N_his`/`C_his` (`GGGSGGGS+HHHHHH`) 3-oracle tag validation** + matched tagged `-ctl` controls.

---

## 5. Hard Gates & Selection Metrics
All arms are evaluated by identical calibrated gates (`n_predicted_structures == 1` per single-seed call, `3` seeds on Cycle-2 finalists):
- [ ] **Sequence Hygiene Gate:** `cys_cnt == 0` globally; `pro_cnt == 0` & `sequon_cnt == 0` (`Track S1/S2`/`BoltzIF`), or explicit `RFD4-*` tag (`0 Cys`); `ubiquitin_seq_id < 0.70`; `HydroPatch <= 2`; `net_charge` in `[-8, +8]`.
- [ ] **Oracle 1 (Glycosylated `Sushi4` Complex):** `glyco_stereo_ok == 1`, `glyco_ipTM >= 0.65`, `glyco_ipSAE_glycan >= 0.35`, `glyco_core_rmsd <= 2.5 Å`, `glycan_contacts_45 >= 8` (`>= 2` sugar units), `glycan_hbonds_35 >= 3`, `ch_pi_contacts >= 1`, `unsat_buried_stem_polars <= 1` (`0` preferred), **`glycan_delta_rasa >= 120.0 Å^2`**, **`2 <= sushi4_rim_residues <= 4`** (`6–18` heavy atoms on non-floor `Sushi4` rim).
- [ ] **Oracle 2 (Bare-Target Selectivity Gate — Hard Stop):** **`delta_ipTM >= 0.30` AND `bare_ipSAE <= 0.25`** (plus soft `bare_ipTM <= 0.45` ceiling; `3` AF3 seeds on Cycle-2 finalists).
- [ ] **Upstream `ReGlyco` MD Ensemble Gate (Pre-Oracle 3):** `reglyco_clash_free_frac >= 0.70`.
- [ ] **Oracle 3 (Cross-Oracle Gate):** `Boltz-2` or `Chai-1` confirms (`cross_glyco_ipTM >= 0.55`, `cross_core_rmsd <= 3.0 Å`, `cross_delta_ipTM >= 0.20`, `Luthfi 2026` anomeric-O/pucker valid on all co-folds).
- [ ] **Oracle 4 (Inclusive Breadth Gate):** `n_glycoforms_passing >= 1` (`{A1G0F, A3G0F, A4G2F}`); both `multi_glyco_specific` (`2–3/3`) and `single_glyco_selective` (`1/3`) advance without penalty.
- [ ] **Oracle 5 (Intact, Off-Site & Tag Gate):** `mono_plddt >= 80.0`, `mono_rmsd <= 2.0 Å`, `intact_clash_ok == 1` (`ca38 == 0 & hv25 < 5`), `arm2_glyco_stays_on_n624 == 1` (`arm2_glyco_ipTM >= 0.50` & `arm2_glycan_contacts >= 6`), **mandatory `N523`/`N767` off-site decoy pass** (`offsite_glyco_ipTM <= 0.35` & `delta_to_offsite >= 0.25`), plus **`N_his`/`C_his` (`GGGSGGGS+HHHHHH`) 3-oracle tag pass** (`tag_core_rmsd <= 2.5 Å`, `tag_arm2_stays_on_n624 == 1`).

---

## 6. Negative Controls & Bare-Target Counter-Screening
1. **In-Silico Bare Counter-Screen (Oracle 2 + Cross-Oracle):** Every candidate is paired 1:1 against bare unglycosylated `Sushi4` (`AF3` [`3` seeds on finalists] + `Boltz-2`) enforcing `delta_ipTM >= 0.30` and `bare_ipSAE <= 0.25`.
2. **Mandatory Off-Site `N523`/`N767` Glycosylated Decoy Screen (Oracle 5):** Rejects pan-fucose / generic lectin binders (`Didi 2026 Design 15` guard) by verifying weak/absent docking against glycosylated `N523` (`arm2`) and `N767` (`Sushi1/2`) contexts (`offsite_glyco_ipTM <= 0.35`).
3. **Matched Tagged Wet-Lab `-ctl` Scrambling:** For every Cycle-2 finalist (carrying its validated `N_his`/`C_his` `GGGSGGGS+HHHHHH` tag), generate a 1:1 `-ctl` control via `LigandMPNN`/`ProteinMPNN` scrambling all glycan + `Sushi4` interface residues (`<= 5.0 Å`, `0 C/P/sequon`), verified to retain tagged monomer fold (`mono_plddt >= 80`, `mono_rmsd <= 2.0 Å`) while ablating glycosylated `Sushi4` binding (`glyco_ipTM <= 0.35`).

---

## 7. Dry Run, Automated 2-Hour Dry-Test Loop & Cycle 1 -> Cycle 2 Decision Tree
- **User Approval Recorded (`2026-11-24 UTC`):** **User approved the plan & benchmark terms (`2026-11-24 UTC`), with equal head-to-head weight for `RFD3` vs `RFD4` (`40` BBs each) and light `BoltzGen` probe (`10` BBs) in a 2-hour automated dry-test loop (Mini-Cycle 1 -> `Platinum` diagnosis -> Mini-Cycle 2 -> Independent Red-Team Review + HTML report).**
- **Preflight & Technical Dry Run (~15 min on 1× A100 80GB):**
  1. Build & `luthfi2026`-validate `4` `ReGlyco` Level-1 MD conformer targets (`2×A3G0F`, `2×A4G2F`, `50/50` `STEM_NOFUC`/`STEM_FUC`) on `arm2` and `Sushi4` (plus bare/off-site `N523`/`N767` targets).
  2. Pin `rc-foundry==0.2.0` SHA (`RFD3`, `hbplus` absence logged), verify `boltzgen check` (with `R4–R5` unrestricted), and verify `ReGlyco --interact`.
  3. Generate `4` BBs × `2` seqs (`Track S1` vs `Track S2`) per arm (`12` BBs, `24` seqs total) -> run Oracles 1–2 + upstream `ReGlyco` check + Oracle 3 end-to-end. **Dry-Run Pass Bar:** `0` crashes, `100%` `Luthfi 2026` ring/anomeric-O validity, `0 Cys / 0 Pro`, `<= 15 min` wall time.
- **Approved 2-Hour Automated Dry-Test Loop (Mini-Cycle 1 -> `Platinum` Diagnosis -> Mini-Cycle 2 -> Red-Team Review + HTML Report):**
  - **Mini-Cycle 1 (`90` BBs total, equal head-to-head `RFD3` vs `RFD4` + light `BoltzGen` probe):** `Arm B (RFD3)` `40` BBs (`10` × `4` conformers, `50/50` `STEM_NOFUC`/`STEM_FUC`), `Arm A (RFD4)` `40` BBs (`10` × `4` conformers, `RFD4-*` + `Track S2`), and `Arm C (BoltzGen)` `10` BBs (`60..72` & `77..100` aa, `R4–R5` unrestricted) -> Oracles 1–2 + upstream `ReGlyco` + Oracles 3–5.
  - **`Platinum` Mid-Loop Diagnosis -> Mini-Cycle 2:** Apply Branches 1–4 below based on Mini-Cycle 1 diagnostics, re-allocate Mini-Cycle 2 BBs/resampling (`2-round iterative LigandMPNN <-> AF3`), complete 3-seed finalists + `N523`/`N767` + `His6`-tag validation, then run **Independent Red-Team Review** (`Argon` `check_sequences` + `check_privacy` + stereochemistry) and generate the HTML report before seeking approval for any full `320`-BB Cycle-1 scale-up.
- **Full-Scale Cycle 1 Target Reference (`320` BBs, pending Dry-Test Loop readout):** `Arm B (RFD3)` `240` BBs (`75%`), `Arm A (RFD4)` `40` BBs (`12.5%` probe), `Arm C (BoltzGen)` `40` BBs (`12.5%` probe).
- **Cycle 1 -> Cycle 2 Autonomous Decision Tree (~90 min GPU):**
  - **Branch 1 (Bare Leakage: `glyco_ipTM >= 0.65` BUT `bare_ipSAE > 0.25` or `delta_ipTM < 0.30`):** Cut `Sushi4` rim anchor to `2` residues (`6–8` heavy atoms), enforce `not_binding` on bare floor `623, 626–628`, and raise `select_buried` (`CFG=2.0`) on `R1–R5` stem atoms.
  - **Branch 2 (Weak Polar Sugar Binding / Buried Unsat Polars):** Run **2-round iterative `LigandMPNN <-> AF3` resampling** (`Butcher 2025`, fixing `Sushi4` rim motif + `Track S2` exterior) on top Cycle-1 backbones + `RFD3` partial diffusion around near-misses.
  - **Branch 3 (Off-Site `N523`/`N767` Cross-Reactivity in `STEM_FUC`):** Shift Cycle-2 weight toward `STEM_NOFUC` + `A3G0F`/`A4G2F` inner-branch contacts (`R3–R6`) to break pan-fucose binding.
  - **Branch 4 (Clear Cycle-1 Winners):** Scale top arm/conformers (`200` new BBs), run **3-seed AF3** on Cycle-2 finalists, complete Oracle 4 (`{A1G0F, A3G0F, A4G2F}`) + Oracle 5 (`arm2`, `N523`/`N767`, `N_his`/`C_his` tag test, tagged `-ctl`), and run `Argon` `check_sequences` + `check_privacy` audit.
