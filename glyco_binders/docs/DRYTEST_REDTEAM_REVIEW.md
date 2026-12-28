# Independent Red-Team Scientific Review: N624-G01 Mini-Cycle 1 Dry-Test Loop

**Review Scope:** [N624_glyco_pipeline_plan.md](file://<HOME>/Desktop/protein-design/glyco_binders/docs/N624_glyco_pipeline_plan.md), `glyco_binders/results/mc1/{mc1_arm_summary,mc1_master,o1_scored,o2_bare_scored,reglyco_scores,timings}.tsv`, [n624_glyco_bench.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_glyco_bench.py), [n624_glyco_mc1.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_glyco_mc1.py), plus verified AF3 stereochemistry and Arm B/C runtime diagnostics as of `2026-11-24T12:23Z`.  
**Reviewer Posture:** Independent Red-Team Scientific Reviewer (zero prior involvement in Stage-2 `N624-G01`).

---

## 1. Verdict: `REDESIGN` (Hard Hold on Any `>= 500`-BB Production Run)

**Decision:** **DO NOT** scale to a `>= 500`-backbone overnight production campaign under the current pipeline, scoring gates, and conditioning setup. Execute a targeted **pipeline/gate redesign + Mini-Cycle 2 rescue loop** first.

### Quantitative Mini-Cycle 1 Scorecard (`12:23Z` Snapshot)

| Criterion | Plan / Code Gate | Observed MC1 Result | Status |
|---|---|---|---|
| **All-Oracle Pass Rate** | `all_oracles_pass == 1` | **`0 / 59` (`0.0%`)** (`o1=0, o2=0, o3=0, o5=0`) | FAIL |
| **Arm Coverage (`RFD4` / `RFD3` / `BoltzGen`)** | `40` / `40` / `10` BBs head-to-head | **`18` surviving RFD4 BBs (`59` designs)**; **`0` RFD3** (in flight); **`0` BoltzGen** (YAML crash) | INCOMPLETE (`1/3` arms) |
| **AF3 Glyco Complex (`glyco_ipTM`)** | `>= 0.65` (plan) / `>= 0.60` (code) | Max **`0.4600`** (`bb02_s1_1`), 2nd **`0.4400`** (`bb02_s1_2`) | FAIL |
| **Glycan-Specific `ipSAE` (`glyco_ipSAE_glycan`)** | `>= 0.35` (plan) / `>= 0.30` (code) | Max **`0.0600`** (`bb02_s1_1`), **`0.0587`** (`bb02_s1_2`) | FAIL (`~6x` below gate) |
| **Bare Selectivity (`delta_ipTM`)** | `>= 0.30` & `bare_ipSAE <= 0.25` | Max **`0.2900`** (`2` ties); `3/40 >= 0.25` (`0 >= 0.30`) | NEAR-MISS / FAIL |
| **Pose Fidelity (`glyco_core_rmsd`)** | `<= 2.5 Å` | Min **`4.69 Å`** (non-binder); top hits **`15.10–25.34 Å`** | SEVERE FAIL |
| **Sushi4 Protein Footprint (`sushi4_rim_residues`)** | `2–4` res (`6–18` heavy atoms) | **`4–21`** res (`58/59 >= 5`); top hits **`10–11`** res (`27–36` atoms) | FAIL |
| **Aromatic Sugar Stacking (`ch_pi_contacts`)** | `>= 1` | **`0 / 59` (`0.0%`)** | COMPLETE FAIL |
| **Raw AF3 Stereochemistry (`glyco_stereo_ok`)** | `1` (`110–130°`, `1.35–1.55 Å`) | **`0 / 59`** (`150.7–170.0°`, `1.22–1.34 Å` on `6/6` raw AF3 CIFs) | BROKEN GATE / UNRELAXED |
| **Cross-Oracle (`Boltz-2` / `Chai-1`)** | Consistent confirmation + bare check | `Boltz-2` **`0.64–0.95`** (0.9284 on 0-contact `bb07_s1_1`); `Chai-1` not run | FALSE-POSITIVE CRISIS |
| **Oracle 5 (`arm2`, `N523`/`N767`, `intact`, `His6`)** | Mandatory competition & off-site | **`0 / 59` tested** (all blank) | UNTESTED |

**Core Rationale for `REDESIGN`:** Scaling a broken or uncalibrated loop to `>= 500` backbones (`>2,000` AF3 refolds) will burn multi-day GPU capacity to produce zero wet-lab-viable leads. Right now: (1) the top AF3 hits (`0.44–0.46`) are not holding their designed poses (`15–25 Å` drift) and instead wrap `10–11` `Sushi4` protein residues with **zero `CH–π` contacts**; (2) `Arm B (RFD3)` has not finished scoring and `Arm C (BoltzGen)` crashed; (3) `Boltz-2` is firing severe false positives (`0.93` on non-binders) due to global `iptm` readout and `msa="empty"`; and (4) `glyco_stereo_ok` rejects `100%` of unrelaxed AF3 structures, including target-only baselines.

---

## 2. Core Pan-Glyco Hypothesis Flaws & Mechanistic Traps

### 2.1 Why `A4G2F`-Conditioned `bb02` Dominated—and What Is Physically Happening
All three designs achieving `delta_ipTM >= 0.25` came from `bb02`-indexed `RFD4` backbones, led by two `A4G2F`-conditioned `LigandMPNN` (`Track S1`) designs:
- **`a_a4g2f_stem_nofuc_bb02_s1_1` (`82 aa`):** `glyco_ipTM = 0.4600` (`vs_target = 0.29`, `vs_glycan = 0.56`), `bare_ipTM = 0.1700` (`delta = +0.29`), `glycan_contacts_45 = 39` across `7` sugar units, `glycan_delta_rasa = 494.26 Å^2`, `glycan_hbonds_35 = 3`, **`unsat_buried_stem_polars = 7`**, `ch_pi_contacts = 0`, `core_rmsd = 25.34 Å`, `sushi4_rim_residues = 10` (`27` atoms), `ReGlyco = FAIL` (`v2_frac17 = 0.0774`, `v2_median_mind = 1.2359 Å`; `reglyco_scores.tsv` shows `frac_lt1.7 = 0.55–0.74`). In Oracle 4, it scored **`A3G0F = 0.67`**, `A3G0 = 0.59`, `A4G2F = 0.46`, `A1G0F = 0.37`.
- **`a_a4g2f_stem_fuc_bb02_s1_2` (`63 aa`):** `glyco_ipTM = 0.4400` (`vs_target = 0.55`, `vs_glycan = 0.56`), `bare_ipTM = 0.1500` (`delta = +0.29`), `glycan_contacts_45 = 8` across `4` sugar units, `glycan_delta_rasa = 121.58 Å^2`, `glycan_hbonds_35 = 4`, `unsat_buried_stem_polars = 0`, `ch_pi_contacts = 0`, `core_rmsd = 15.10 Å`, `sushi4_rim_residues = 11` (`36` atoms), `ReGlyco = PASS` (`v2_frac17 = 0.0176`, `v2_median_mind = 2.1593 Å`). In Oracle 4, it scored `A3G0 = 0.56`, `A3G0F = 0.52`, `A4G2F = 0.44`, `A1G0F = 0.41`.

Note first that `bb02` is the 2nd sorted output file per `RFD4` directory (not a single shared scaffold across conditions), but the **A4G2F-conditioned** backbones succeeded relative to `A3G0F` for a clear geometric reason:
1. **Outer-Arm Steric Cradle vs. Lock-and-Key Stem Clamp:** In `n624_glyco_mc1.py`, `RFD4` freezes **all** heavy atoms of the 12-sugar `A4G2F` tree via `C_CRD`. Diffusing against the wide tetra-antennary `A4G2F` canopy forces larger concave helical cradles (`82 aa` on `nofuc_bb02`), whereas `A3G0F` allows tighter, poorly matched poses. However, `bb02_s1_1` is **not** executing lock-and-key stem clamping: it scored **lowest** on its own `A4G2F` design target (`0.46`) and `A1G0F` (`0.37`), while jumping to `0.67` on `A3G0F` (`9` sugars). Physically, `A4G2F`'s extra `R9` GlcNAc and `R10/R11` Gal branches clash slightly with the deep `494 Å^2` pocket, `A1G0F` under-fills it, and tri-antennary `A3G0F` (`9` sugars) happens to fill the cavity volume—confirming **outer-arm volume matching** rather than stem specificity. `ReGlyco` confirms this steric vulnerability: `55–74%` of unbound MD conformers (`frac_lt1.7`) collide `< 1.7 Å` with the frozen `bb02_s1_1` complex.
2. **Rigid-Body Pose Drift (`15.1–25.3 Å`) & `Sushi4` Hijack (`10–11` Residues):** Because `RFD4` conditioned on `arm2` (`215 aa`) with rigid glycan coordinates and **zero `CH–π` aromatics**, AF3 (`Sushi4` `63 aa` + flexible glycan) discards the designed stem pose completely—translating/rotating the binder by `15.1–25.3 Å` to latch onto **`10–11` `Sushi4` residues (`27–36` heavy atoms)**. On `bb02_s1_2`, `vs_target_iptm = 0.55` vs `36` Sushi4 heavy atoms and only `8` glycan-adjacent binder atoms (`121.6 Å^2` barely clears `120 Å^2`): the binder is primarily a marginal `Sushi4` protein-surface binder using the glycan as an auxiliary wedge. That explains why a minor exterior sequence change on the exact same backbone (`a_a4g2f_stem_nofuc_bb02_s2_1`) drives `bare_ipTM` up to **`0.4400`** (`delta_ipTM = -0.1000`) while hitting `0.68` on minimal `A1G0F`—it is latching onto bare `Sushi4`.
3. **The `CH–π` Deficit (`0/59`) & Conformational Entropy / Desolvation Trap:** Immobilizing `7` sugar units (`494 Å^2`, `bb02_s1_1`) freezes roughly a dozen flexible glycosidic `φ/ψ/ω` torsions, paying a large `-TΔS` conformational entropy penalty. Real glycan-binding proteins pay that entropy cost via **face-to-face `CH–π` stacking** (`Trp/Tyr/Phe` against axial `C–H` faces) plus satisfied bidentate H-bonds. Here, **`59/59` designs had `ch_pi_contacts = 0`** (`<= 4.5 Å` centroid cutoff), and `bb02_s1_1` left **`unsat_buried_stem_polars = 7`**—imposing a severe desolvation penalty (`~14–35 kcal/mol`). Conversely, `bb02_s1_2` avoided desolvation (`unsat = 0`, `hbonds = 4`, `ReGlyco PASS`), only by sitting superficially on the periphery (`8` glycan contacts, `glyco_ipSAE_glycan = 0.0587`).

### 2.2 `A3G0` Afucosylated vs. `FUC` Pan-Coverage & Intact Factor C Risk
- **Afucosylated (`A3G0`) Drop-Off:** `STEM_FUC`-conditioned designs show brittle fucose dependence (`a_a4g2f_stem_fuc_bb02_s2_2`: `A3G0F = 0.50` vs **`A3G0 = 0.08`**; `a_a3g0f_stem_fuc_bb02_s1_1`: `A1G0F = 0.46` vs `A3G0 = 0.16`). Meanwhile `bb02_s1_2` (`STEM_FUC`) scored `A3G0 = 0.56 >= A3G0F = 0.52`, proving it never formed a dedicated fucose pocket. Relying solely on `STEM_FUC` risks losing all afucosylated/high-mannose N624 species while inviting pan-fucose lectin cross-reactivity at `N523`/`N767`.
- **Intact Factor C (`arm2` + `N523`/`N767`) Blind Spot:** **0/59 designs were tested in Oracle 5** (`arm2_glyco_ipTM`, `intact_clash_ok`, `N523`/`N767` decoys all blank). Because AF3 shifted every top hit by `15–25 Å` across `10–11` residues of the isolated `63-aa` `Sushi4` crop, shifted poses risk clashing with `arm2` (`436–573` CTLD/Neck) or `637–650` C-flank in intact Factor C.

---

## 3. Benchmark, Scoring & Oracle Validity Critique

### 3.1 Arm Comparison Integrity & Backbone Collapse (`RFD4` vs. `RFD3` vs. `BoltzGen`)
1. **Incomplete Head-to-Head (`1/3` Arms Scored):** `mc1_master.tsv` contains `59` `A_rfd4` rows, **`0` `B_rfd3` rows** (`ARMB_PID=3911094` running in background after `atomworks==2.2.0`/`biotite==1.6.0`/`C1..N1` fixes), and **`0` `C_boltzgen` rows** (exited in `20s` twice on MC1 `binding_types` YAML errors). Concluding generator superiority is impossible until `RFD3` and `BoltzGen` complete.
2. **`BoltzGen` Dual YAML Bug:** `n624_glyco_mc1.py` emitted `{"chain": {"id": ch, "binding": "all"}}` on sugar chains `C..F` (invalid `binding_types` constraint) and omitted `not_binding` on distal `R6–R8` (`I, J, K`); separately, `n624_glyco_bench.py` `build_boltzgen_glyco_dict` included only `chain A` when given `.cif`, dropping glycan chains.
3. **Low `RFD4` Diversity & `rfd4_raw` / `Track S2` Failure:** Only **`18 / 40` (`45%`)** `RFD4` backbones survived (`2/10` in `A3G0F STEM_NOFUC`), and all `3` hits with `delta >= 0.25` came from `bb02` backbones. `rfd4_raw` (`0/8` viable) demoted `pro_cnt`, `sequon_cnt`, and `ala_frac` to warnings, letting poly-Ala/Ser/Pro/sequon sequences waste AF3. In `Track S2`, `_replace_chain_b_resnames` strips all side-chain atoms beyond `CB` across the entire binder—including the fixed `<= 6 Å` pocket—and runs `SolubleMPNN` without `--ligand_mpnn_use_atom_context 1`, destabilizing the interface and raising `bare_ipTM` (`0.44` on `nofuc_bb02_s2_1`).

### 3.2 The `Boltz-2` False-Positive Crisis (`0.64–0.95` Across All 12 Tested)
All `12` `Boltz-2` runs scored `cross_glyco_ipTM` in `0.6423–0.9479`—anti-correlated with AF3 (`bb07_s1_1`: AF3 `0.20`, **`glycan_contacts_45 = 0`**, `ReGlyco v2_median_mind = 6.76 Å`, yet **`Boltz-2 = 0.9284`**):
1. **Wrong Metric (`n624_glyco_mc1.py` line 654):** Extracts global `dat["iptm"]` (inflated by covalent protein–sugar and sugar–sugar bonds) rather than binder `B` vs glycan/target `pair_chains_iptm`.
2. **Missing Target MSA (`msa: empty` asymmetry):** Calls `build_boltz2_glyco_yaml` without `msa_path`, forcing single-sequence folding for `63-aa` `Sushi4` while AF3 uses full MSA.
3. **Zero Bare Counter-Screen (`cross_delta_ipTM`):** No paired bare `Boltz-2` YAMLs or `cross_core_rmsd` were generated, and `Chai-1` was never invoked.

### 3.3 `ReGlyco`, `glyco_stereo_ok`, and Scorer Calibration Defects
1. **`glyco_stereo_ok` Raw AF3 Artifact + Missing Anomeric Check:** Raw AF3 (`REC=3`) fails `[110, 130]°` and `[1.35, 1.55] Å` across `6/6` target baselines (`150.7–170.0°`, `1.22–1.34 Å`). Restrained relaxation is required before stereochemical scoring, plus a **signed `C1` improper/chiral check** for `α <-> β` epimerization (`Luthfi 2026`) and exact `GLYCOFORM_TREES` parent edge matching.
2. **`ReGlyco` Rigid-Protein Trap & Inverted Gate:** `n624_glyco_mc1.py` overrides the planned `<= 0.30` clash gate (`reglyco_clash_free_frac >= 0.70`) with `max(v2_frac17) <= 0.05` across all `6` glycoform families (including `hm`), allowing `0`-contact non-binders (`bb07_s1_1`, `0.0092`) to pass `ReGlyco`.
3. **`ipSAE_glycan`, `glycan_hbonds_35`, & Threshold Drift:** `_d0_glycan = 2.0 Å` over `< 10 Å` PAE pairs dilutes `glyco_ipSAE_glycan` to `<= 0.06` (`6x` below gate); `glycan_hbonds_35` lacks donor/acceptor & angle typing; plan vs code disagree (`0.65` vs `0.60`; `0.40` vs `0.45`).

---

## 4. Wide Alternative Strategies for Maximizing Wet-Lab Hit Rate

1. **Iterative `LigandMPNN <-> AF3` (2–3 Cycles) + Aromatic `CH–π` Enrichment (`W/Y/F`) & Negative `Sushi4` Design:** Seed Cycle-2 directly from AF3-docked poses (after `arm2` clash check) with pocket `W:+2.0, Y:+1.5, F:+1.0` bias (exempting verified `CH–π` aromatics from 1D `HydroPatch`, evaluating `HydroPatch` on unbound solvent patches), plus charge-neutral/repulsive negative design on `> 5 Å`-from-sugar `Sushi4` contacts to prune `sushi4_rim_residues` to `2–4`.
2. **2-Binder Cocktail (or Tandem Bispecific) vs. Forced Single Pan-Binder:** Pair a **Class I Core-FUC + `R1–R3` Specialist** (verified against `N523`/`N767`) with a **Class II Afucosylated `A3G0`/`Man` Inner-Branch Cradle** as an equimolar pool or `GS`-linked bispecific to guarantee experimental pan-coverage.
3. **Disulfide-Free / `0-Pro` Lectin Motif-Scaffolded Grafting (`RFD3`):** Extract conserved `Trp/Tyr` + bidentate `Asp/Glu` + `Asn/Arg` carbohydrate-binding triads from crystal lectin structures bound to `GlcNAc`/`Man`/`Fuc`, align onto `ReGlyco` `N624` stem sugars, and motif-scaffold (`65–95 aa`, `0 Cys / 0 Pro`) anchored to `2–3` `Sushi4` rim residues.
4. **Complete `Arm B (RFD3)` with `hbplus` + Fix `Arm C (BoltzGen)`:** Install `hbplus` to unlock `RFD3` `select_hbond_donor/acceptor` conditioning before committing any full GPU wave.

---

## 5. Top-5 Mandatory Pre-Production Changes

1. **Insert Restrained Force-Field Relaxation (`OpenMM`/`AMBER-GLYCAM` or `Rosetta`) + Signed `C1` Anomeric Check Prior to `Oracle 1` Scoring:** Verify `ΔRMSD <= 1.25 Å`, `[110, 130]°`, `[1.35, 1.55] Å`, and `α/β` chirality (`6/6` target baselines `glyco_stereo_ok == 1`).
2. **Fix `Boltz-2` False-Positive Pipeline & Wire `Chai-1` Co-Oracle:** Pass target MSA (`msa_path`), score binder-vs-glycan/target `pair_chains_iptm`, run paired bare `Boltz-2` counter-screens (`cross_delta_ipTM`), and wire `Chai-1`. (`bb07_s1_1` must score `< 0.35`).
3. **Repair `RFD4` / `Track S2` / `BoltzGen` Conditioning & Enforce `0 Cys / 0 Pro / 0 Sequon`:** Reject `rfd4_raw` `Pro/Cys/sequon/high-Ala` pre-AF3; retain/pack pocket side chains in `Track S2` or replace with 2-cycle `AF3 <-> LigandMPNN` (`W/Y/F` bias); fix `BoltzGen` glycan CIF + `binding_types`; install `hbplus` for `RFD3`.
4. **Recalibrate Scorers, Reconcile Thresholds, & Un-Invert `ReGlyco`:** Use donor–acceptor H-bonds, `< 5 Å` interface PAE or calibrated `d0` for `ipSAE_glycan`, unified gates, and target-matched `ReGlyco` (`v2_frac17 <= 0.30` AND `glycan_contacts_45 >= 8`).
5. **Pass Mandatory Mini-Cycle 2 Gate (`Arm B RFD3` + Fixed `Arm C` + `Oracle 5` on `bb02` / `bg_bb03_lmpnn1` / Top `RFD3`) Before Any `>= 500`-BB Run:** Require `>= 2` distinct backbones passing `Oracle 1–3 + Oracle 5` (`ch_pi >= 1`, `unsat <= 1`, `core_rmsd <= 3.0 Å`, `sushi4_rim_residues <= 5`, `arm2_glyco_stays_on_n624 == 1`).
