# Stage-2 (`N624-G01`) Run 2 (Mini-Cycle 2): Composite-Epitope Scientific & Engineering Plan

- **Campaign:** `N624-G01` (Factor C UniProt `P28175`, site `Asn624` / `Sushi4` residues `574–636`, `arm2` residues `436–650`)
- **Date:** `2026-11-24 UTC`
- **Status:** `APPROVED FOR PATCHES + SMOKE DRY RUN -> TRACK 2A CHECKPOINT` (`2026-11-24 UTC` user `"go"` + scope update discarding `BoltzGen` (`Arm C`) and `Boltz-2`; `Neon` authorized for Run-2 patches + `pytest` + `~8 min` smoke dry run -> `Track 2A ~40 min` checkpoint; Track 2B gated on Track 2A results)
- **Scope Guard:** Stage-1 bare-epitope delivered binders (`ready_to_test/N624-B02_2026-11-24/`) are strictly frozen and untouched. Zero company MS occupancy numbers, zero raw AA sequences, zero server host/IP details, and zero PII appear in this document.

> **Decision Summary:** Pivot Run 2 (`Mini-Cycle 2`) from sugar-only binding with a mandatory `CH–π` gate to a **polypeptide-anchored composite epitope** (`~70–80%` affinity on `6–14` adjacent `Sushi4` rim residues + directed H-bond networks and proximal steric walls around `GlcNAc2Man3 ± Fuc`), evaluated by **assay-usable `Glyco > Bare` differential (`Δ`)**, pure-Python Lawrence & Colman `SC`, `tmol 0.2.0` (`BSD-3`) relaxation, and `ReGlyco` (`AF3` for Oracles 1/2/4/5; `BoltzGen` & `Boltz-2` discarded; `Chai-1` `Apache-2.0` optional finalist concordance only). Combined single-A100 matrix: **`~2.0–2.2 h`** (`Track 2A ~40 min` MC1 lead rescue & checkpoint -> `Track 2B ~1.3–1.5 h` fresh `60`-BB RFD4-heavy campaign: `25` `RFD4` plain + `25` `RFD4` step-30 beam + `10` `RFD3`).

---

## 1. Strategic Pivot, Verified Toolset & Literature-to-Run-2 Mapping

### 1.1 Explicit Strategic Pivot (`2026-11-24 UTC`)
1. **Wet-Lab Binding Success First (Composite Polypeptide + Sugar Epitope):** Do not force binders to derive primary binding free energy solely from the flexible `N624` carbohydrate stem. Anchor `~70–80%` of complex stability on the adjacent `Sushi4` polypeptide rim (`6–14` rim residues; excluding the `623/626–628` bare floor from hotspots) under validated protein–protein interface (`PPI`) quality criteria (`glyco_ipSAE_min`, shape complementarity `SC`, and `tmol` interface energy density `ΔE_tmol/ΔSASA`).
2. **Assay-Usable `Δ` (`Glyco > Bare`) Over Zero Bare Binding:** Moderate baseline binding to bare `Sushi4` is explicitly acceptable whenever the glycosylated `N624` state produces a strong, assay-usable positive shift (`ΔipTM >= +0.20` or `[bare_ipTM <= 0.45 and glyco_ipTM >= 0.65]`, `ΔipSAE_total >= +0.15`, `ΔipSAE_min >= +0.15`, and `ΔE_tmol <= -8.0 REU`), driven by directed hydrogen bonds (`>= 2`) and proximal steric walls around `GlcNAc2Man3 ± Fuc` while clearing outer antennae (`ReGlyco v2_frac17 <= 0.30`).
3. **Demote `CH–π` Stacking (`W/Y/F`) to Non-Gating Bonus:** `Carbon`'s sweep confirms **zero** 2024–2026 peer-reviewed or preprint studies validate *de novo* *trans* N-glycan core protein binders. Moreover, Didi et al. (`2026`) showed L-fucose `CH–π` stacking (`Design 15`) drove pan-A/B cross-reactivity, whereas directed `Tyr` H-bonds (`Design 3`) yielded specificity. Removing `ch_pi_contacts >= 1` as a hard gate prevents rejecting legitimate H-bond pockets while retaining `CH–π >= 1` (`<= 5.0 Å`, `<= 35°` tilt) as a ranking tie-breaker.
4. **Minimal Licence-Clean Toolset (Zero Unnecessary Dependencies):**
   - **`tmol 0.2.0` (`BSD-3`, GPU):** Structure relaxation (`beta2016`, `param_db=ctx.parameter_database` fix) + `E_tmol` / `ΔE_tmol` / `ΔSASA`.
   - **Pure-Python Lawrence & Colman `SC` (`Biotite`/`SciPy`):** Calibrated directly against the `16` delivered `N624-B02` Rosetta `sc_value` benchmarks (`scripts/design/n624_glyco_physics.py`).
   - **`OpenMM` (`envs/afhall`):** Strictly **backup contingency only**, invoked if `tmol 0.2.0` fails post-relax pyranose pucker checks.
   - **`Rosetta 3.13` & `hbplus`:** Excluded from Stage-2 production (`Rosetta` non-profit licence; `hbplus` is not installed and `RFD3` operates cleanly without it).

### 1.2 Verified Literature-to-Run-2 Mapping Table

| Literature / Benchmark Source | Core Empirical Finding | Concrete Run-2 (`N624-G01` MC2) Implementation |
|---|---|---|
| **Corley et al. (`RFD4-Proteina`, Nov 2026)** | Composite PTM binders (`H3pS10` `179 nM`, `H3pT11` `133 nM`) via internal-coord conditioning, atom hotspots (`<4.5 Å`), PLIP H-bonds, and unmodified competition FACS; **zero `CH–π` channel**; `AE` glycan ID `14.0%`. | Expand `Arm A` (`RFD4`) composite `Sushi4` + stem hotspots; drop mandatory `ch_pi` gate; enforce paired bare-vs-glyco `Δ` competition. |
| **Didi et al. (`Proteína-Complexa`, Sep 2026)** | `15/23` free pentasaccharide FP hits (`KD ~12–340 μM`) via **iterative untemplated `RF3` pose feedback + `tmol` H-bond/burial filtering** (`Design 3` Tyr H-bonds selective; `Design 15` L-fuc stacking cross-reactive). | Seed 2-cycle `AF3 <-> LigandMPNN` polish from `arm2`-clean holo AF3 poses (`run2_polish`); treat `CH–π` as non-gating bonus; gate on `glycan_hbonds_35 >= 2`. |
| **Lunn-Halbert et al. (Oct 2026)** | Holo co-folding (`RF3`/`AF3`) + Shrake–Rupley `ΔRASA` jumped hits `1/97 -> 20/43`; apo `AF2` falsely rejected `3/4` pocketed hits. | Keep holo `AF3` + `glycan_delta_rasa` evaluation; never reject strong holo pockets solely for moderate bare affinity. |
| **Overath et al. (2025, `3,766` PPI binders, `11.6%` wet-lab hit rate)** | **`af3_ipSAE_min`** (`PAE<10 Å`, `dist<10 Å`; `med_AP = 0.540`, `med_AUROC = 0.815`, F1-opt `>= 0.61`), `dG/dSASA`, **`sc_value > 0.62`**, `RMSD < 3.73 Å`. Validated internally on `N624-B02` (`BB25-A = 0.6532`, `RFD4-25A = 0.6425`). | Require Tier-1 **`glyco_ipSAE_min >= 0.50`** (`>= 0.40` Tier-2 if `Δ` strong) and **`SC >= 0.62`** on composite interface (`ipSAE_min >= 0.61` bonus). |
| **Butcher (2025, `RFD3`)** | Full-sequence `LigandMPNN` on `RFD3` BBs beats fixed-interface design (`8.67%` vs `6.5%` pass); **2–3 rounds `LigandMPNN <-> AF3`** boosts wet-lab conversion. | Test **full-sequence `LigandMPNN`** on `RFD3` BBs head-to-head against pocket-fixed exterior `SolubleMPNN` polish; adopt 2-cycle `AF3 <-> LigandMPNN`. |
| **Stark et al. (2025, `BoltzGen`)** | Explicit `binding`/`not_binding` + `bond:` specs; length sensitivity (`73–76 aa` drop-off). | **Discarded from Run 2 (`2026-11-24 UTC`):** `Arm C` (`BoltzGen`) & `Boltz-2` removed to focus GPU time on high-throughput `RFD4` + `RFD3` + `AF3` + `ReGlyco` (`Chai-1` optional finalist check only). |
| **Luthfi et al. (2026, `AF3` Glycan Benchmark)** | `AF3` SMILES inputs fail `85.8%` of glycans vs explicit CCD + covalent linkage specs. | Strictly keep `AF3` `CCD + bondedAtomPairs` JSON construction across all oracles. |
| **Singh & Fadda (`ReGlyco 2026`)** | `~20%` steric clash reduction across outer N-glycan arm ensembles when gated alongside interface contact retention. | Un-invert `ReGlyco` filter: require **`v2_frac17 <= 0.30` AND `glycan_contacts_45 >= 8`** across multi-arm ensembles. |

---

## 2. Hypothesis & Composite-Epitope Scientific Model

### 2.1 Falsifiable Pre-Registered Hypotheses
- **`H1` (Composite Epitope Rescue):** Widening `Sushi4` rim anchoring from MC1's artificial `2–4` residues (`6–18` atoms) to `6–14` rim residues while preserving `>= 8` proximal stem contacts (`NAG1 ± FUC - NAG2 - BMA`) and `>= 2` directed glycan H-bonds will raise `glyco_ipSAE_min` (`>= 0.50`) and `SC` (`>= 0.62`) while sustaining assay-usable `Δ` (`ΔipTM >= +0.20`, `ΔE_tmol <= -8.0 REU`).
- **`H2` (`tmol` Geometry Repair + 2-Cycle Pose Polish):** Post-AF3 `tmol 0.2.0` (`param_db=ctx.parameter_database`) removes raw-AF3 `N`-glycosidic linkage strain (`143.41° -> 119.03°`), and 2-cycle `AF3 <-> LigandMPNN` sequence polish seeded from `arm2`-clean holo AF3 poses stabilizes binder geometry (`glyco_core_rmsd <= 2.5 Å`) relative to Cycle-1 drifted poses (`15.1–29.4 Å` in MC1).
- **`H3` (`RFD3` Full-Sequence vs Pocket-Fixed Polish — Butcher 2025):** On `RFD3` (`Arm B`) backbones, full-sequence `LigandMPNN` (`Track F1`) achieves equal or higher `Tier-1/Tier-2` conversion than pocket-fixed `SolubleMPNN` exterior polish (`Track S2`) when scored after `tmol` relax.
- **`H4` (Fucose-Tolerant Pan-Glyco Specificity):** Stem-anchored composite binders passing `ReGlyco v2_frac17 <= 0.30` generalize across `{A1G0F, A3G0F, A4G2F}` **and afucosylated `A3G0`** (`>= 2/4` incl. `A3G0`) while remaining inactive against glycosylated off-site domains (`N523`/`N767` `A3G0F` `ipTM <= 0.35`).

### 2.2 Statistical Independence & Cohort Accounting
- **Primary Unit of Independence:** `parent_backbone_id` (`source_backbone`). Multiple sequences (`LigandMPNN`, `SolubleMPNN`, or Cycle-2 polish variants) derived from one backbone are tracked as sequence-level diversity (`design_id`), never counted as independent backbone hits when calculating yield or making production Go/No-Go decisions.
- **Pre-Declared Cohorts & No Silent Drops:** Track 2A evaluates all `4` MC1 leads; Track 2B evaluates exactly `60` backbones (`25 Arm A RFD4 high/midpeak plain + 25 Arm A RFD4 high/midpeak + zero-oracle step-30 clean-prediction H-bond/clash beam search + 10 Arm B RFD3`, split `50/50` `STEM_NOFUC` vs `STEM_FUC` per arm; `Arm C BoltzGen` discarded). Failed generations or crashed predictions are recorded explicitly with status/failure codes in `mc2_master.tsv`.

### 2.3 Empirical Audit of Mini-Cycle 1 (`131` Designs) & Rationale for Pivot
Across `glyco_binders/results/mc1/mc1_master.tsv` (`59` `A_rfd4` + `72` `B_rfd3`; `Arm C` exited early on YAML/CIF bugs), `0/131` designs passed MC1's strict Oracle-1 gate because MC1 forced an artificial `2–4` `Sushi4` rim-residue ceiling, required `ch_pi_contacts >= 1`, omitted `tmol` relaxation, left `Track S2` stripping pocket sidechains, lacked `Boltz-2` MSA + `pair_chains_iptm`, and inverted `ReGlyco`. Crucially, **four leads** already demonstrated strong `Glyco > Bare` `Δ` by organically anchoring `9–11` `Sushi4` rim residues + `8–39` glycan contacts (`0` `CH–π` contacts across all four):

| Lead `design_id` (MC1) | Arm / Track / Seed Target | Length | `glyco_ipTM` (`vs_tgt` / `vs_gly`) | `glyco_ipSAE` (`tot` / `gly`) | `bare_ipTM` / `bare_ipSAE` | `ΔipTM` / `ΔipSAE` | `glycan_c45` (`sugars`, `hb`, `unsat`, `ΔRASA`) | `rim_res` (`atoms`) | Core Drift (`rmsd`, Å) | Current Gap (`Oracle 4` / `ReGlyco` / `Oracle 5`) |
|---|---|---:|---|---|---|---|---|---|---|---|
| `b_a3g0f_stem_fuc_bb05_s2_2` | `B_rfd3` / `hybrid_solmpnn` / `A3G0F` | `66 aa` | `0.6200` (`0.620` / `0.710`) | `0.1721` / `0.1052` | `0.3500` / `0.0132` | **`+0.2700` / `+0.1589`** | `21` (`6`, `1 hb`, `2`, `223.7`) | `9` (`32`) | `29.44` | `O4`/`ReGlyco`/`O5` unscored; `hb=1`, `unsat=2` |
| `a_a4g2f_stem_nofuc_bb02_s1_1` | `A_rfd4` / `ligandmpnn` / `A4G2F` | `82 aa` | `0.4600` (`0.290` / `0.560`) | `0.0396` / `0.0600` | `0.1700` / `0.0000` | **`+0.2900`** / `+0.0396` | `39` (`7`, `3 hb`, `7`, `494.3`) | `10` (`27`) | `25.34` | `O4` `A3G0F=0.67`, `A3G0=0.59`; `ReGlyco 0.0774`; `unsat=7`; `O5` unscored |
| `a_a4g2f_stem_fuc_bb02_s1_2` | `A_rfd4` / `ligandmpnn` / `A4G2F` | `63 aa` | `0.4400` (`0.550` / `0.560`) | `0.1157` / `0.0587` | `0.1500` / `0.0000` | **`+0.2900`** / `+0.1157` | `8` (`4`, `4 hb`, `0`, `121.6`) | `11` (`36`) | `15.10` | `O4` `0.41/0.52/0.44/0.56`; `ReGlyco 0.0176` (`pass=1`); `O5` unscored |
| `a_a3g0f_stem_fuc_bb02_s1_1` | `A_rfd4` / `ligandmpnn` / `A3G0F` | `66 aa` | `0.3300` (`0.230` / `0.410`) | `0.0119` / `0.0426` | `0.0700` / `0.0000` | **`+0.2600`** / `+0.0119` | `16` (`4`, `1 hb`, `4`, `237.2`) | `10` (`39`) | `25.25` | `O4` `0.46/0.33/0.11/0.16`; `ReGlyco 0.0990`; `O5` unscored |

*Diagnostic Takeaway:* Every MC1 lead rotated/shifted (`15.1–29.4 Å` `core_rmsd`) onto an organic `9–11`-residue `Sushi4` rim + glycan-stem composite cradle. Track 2A immediately tests whether those untemplated `AF3` poses survive `tmol` + `Oracle 5` and gain `ipSAE_min` / `SC` / `ΔE_tmol` under Cycle-2 `AF3 <-> LigandMPNN` polish.

### 2.4 Chaperone Dataframe Block Schema & Provenance (`block_io_schema`)
Each stage consumes and emits TSV tables with immutable identifiers, explicit `.done_<stage>` markers, and BioNeMo/Chaperone completeness (`n_predicted_structures == diffusion_samples`):
- **Lineage Keys:** `campaign_id`, `cycle` (`mc2_t2a` / `mc2_t2b`), `arm` (`A_rfd4_plain`, `A_rfd4_beam`, `B_rfd3`), `target_glycoform`, `hotspot_mode` (`STEM_NOFUC` / `STEM_FUC`), `parent_backbone_id` (`source_backbone`), `sequence_track` (`ligandmpnn_full`, `hybrid_solmpnn`, `polish_c2`), `design_id`, `n_predicted_structures`.
- **Stage Checkpoints:** `S0_prep` -> `S1_backbone_gen` -> `S2_seq_hygiene` (`0 Cys/0 Pro/0 N-X-S/T/Ala<=0.25`) -> `S3_o1_o2_tmol_sc` (`Sushi4` glyco + bare AF3 -> `tmol 0.2.0` -> stereo/SC/`ΔE_tmol`) -> `S4_polish_c2` (2-cycle `AF3 <-> LigandMPNN` on `arm2`-clean poses) -> `S5_o4_o5_reglyco_tag` (`{A1G0F, A3G0F, A4G2F, A3G0}` AF3, `ReGlyco`, `arm2` AF3, 4-model intact clash, `N523`/`N767` AF3 decoys, monomer AF3, `His6` tag check; optional `Chai-1` `Apache-2.0` finalist concordance).

---

## 3. Core Pre-Run-2 Engineering Fixes (`file:line` Audit; `BoltzGen` & `Boltz-2` Dropped)

### Verified `tmol 0.2.0` Empirical Proof (Benchmark Ahead of Run 2)
On `work` GPU, `pose_stack_from_atom_array(..., prepare_ligands=True, return_context=True)` + `beta2016_score_function(dev, param_db=ctx.parameter_database)` preserved **`12/12` `A4G2F` sugars** in **`8.5 s` context prep + `19.3 s` relax**, repairing raw-AF3 glycosidic strain:
- `ASN:CG–ND2–NAG:C1` angle: **`143.41° -> 119.03°`**
- `ASN:CG–ND2` bond: **`1.026 -> 1.294 Å`** (`ND2–C1 = 1.439 Å`; `Cα` shift `0.60 Å`)

### Pre-Run-2 Patch Specification (for `Neon` Implementation + `tests/` Update)

| # | Target `file:line` | Observed MC1 Defect | Exact Pre-Run-2 Fix |
|---|---|---|---|
| **1** | New `scripts/design/n624_glyco_physics.py`; `scripts/design/n624_glyco_bench.py:967-1120, 1287-1317, 1452-1567`; `scripts/design/n624_glyco_phase1.py:344` | Raw AF3 structures were scored unrelaxed (`143°` linkage strain); `check_glycan_stereochemistry` lacked signed `C1` anomer and full Cremer–Pople `(Q, θ)` pucker; no `ΔE_tmol` or `SC`; `n624_glyco_phase1.py:344` lacked `.cif.gz` support; `ch_pi_contacts` hard-gated at `<=4.5 Å`; `evaluate_glyco_gates` enforced `2–4` rim residues & `ch_pi >= 1`. | Add `n624_glyco_physics.py`: `tmol 0.2.0` relax (`param_db=ctx.parameter_database`, `OpenMM` `envs/afhall` strictly fallback if pucker fails), `ΔE_tmol = E_tmol_glyco - E_tmol_bare` (interface `E_int` + `ΔSASA`), pure-Python Lawrence & Colman `SC` (`Biotite`/`SciPy`, calibrated vs the `16` `N624-B02` Rosetta `sc_value` points). Update `check_glycan_stereochemistry` post-`tmol` with signed `C1` anomer (`β` for `NAG/BMA/GAL`, `α` for `MAN/FUC`) + Cremer–Pople `(Q, θ)` chair pucker. Handle `.cif.gz` in `n624_glyco_phase1.py:344`. Widen `ch_pi` diagnostic (`<= 5.0 Å`, `<= 35°` ring-normal tilt, non-gating bonus). Update `evaluate_glyco_gates` + `tests/test_n624_glyco_bench.py` (`463-475` et seq.) to Run-2 Tier-1/Tier-2 rules. |
| **2** | `scripts/design/n624_glyco_mc1.py:316-333, 450-459` | `_replace_chain_b_resnames` stripped pocket sidechains beyond `CB` (`not in ("N","CA","C","O","CB")`) and invoked `soluble_mpnn` without `--fixed_positions` or ligand context; no Cycle-2 pose feedback existed. | Preserve full fixed-pocket coordinates/sidechains, pass explicit `--fixed_positions` (preserving chain A + glycan context), and add `run2_polish` executing **2-cycle `AF3 <-> LigandMPNN`** seeded from `arm2`-clash-free holo AF3 poses. On `Arm B (RFD3)` BBs, test **full-sequence `LigandMPNN`** (`Butcher 2025` rule) alongside pocket-preserved exterior `SolubleMPNN` polish. |
| **3** | `scripts/design/n624_glyco_bench.py:800-806` | `sequence_track == "rfd4_raw"` downgraded `Pro > 0`, `N-X-S/T > 0`, and `Ala > 0.25` to warnings only, letting non-hygienic sequences burn AF3 GPU cycles. | Remove the `rfd4_raw` warning carve-out so **`0 Cys`, `0 Pro`, `0 N-X-S/T` sequon, `Ala <= 0.25`** is enforced as a strict pre-AF3 hard filter across all tracks (`RFD4` still feeds `LigandMPNN` or must independently satisfy sequence hygiene). |
| **4 (Updated)** | `scripts/design/n624_glyco_phase1.py:42-44`; `scripts/design/n624_glyco_mc1.py:100-120` | `ARM2_RIM_RES` held only `2` residues (`598, 622`); `BoltzGen` (`Arm C`) & `Boltz-2` removed from Run 2 (`2026-11-24 UTC`). | Expand `RFD4` (`Arm A`) & `RFD3` (`Arm B`) composite hotspots natively (`3–5` `Sushi4` rim residues around `N624` + `2–4` proximal stem glycan contacts; `623/626–628` bare floor excluded; `ReGlyco` guards outer-arm clashes); add `A_rfd4_beam` (`use_clean_prediction=true, n_branch=2, beam_width=2, native`). **`BoltzGen` & `Boltz-2` patches dropped as non-gating** (optional `Chai-1` `Apache-2.0` helper `653-721` only for finalist concordance). |
| **5** | `scripts/design/n624_glyco_mc1.py:705`; `scripts/design/n624_v2.py:135-195` | `mc1_report` (`705`) checked `f17 <= 0.05` uncoupled from `glycan_contacts_45 >= 8` (allowing detached non-binders to pass `ReGlyco`); `Oracle 5` (monomer, intact clash, `arm2`, off-site decoys, `His6`) was not wired in Stage-2 runner. | Set `reglyco_pass = int(v2_frac17 <= 0.30 and glycan_contacts_45 >= 8)`; wire `Oracle 5`: monomer AF3, 4-model intact proenzyme clash (`n624_v2.eval_intact_clashes` / `load_intact_refs`), `arm2` (`436–650`) glyco competition AF3, **`N523` `A3G0F` & `N767` `A3G0F` decoys**, and standardized bare **`His6`** placement (`MGSHHHHHHGS-` / `-GSHHHHHH`, `0 Cys/0 Pro/0 sequon`). |
| **6** | `scripts/design/n624_glyco_mc1.py:486, 533, 585` | `build_af3_glyco_json(..., target_msa_json=msa_json)` re-opened and re-parsed the full MSA JSON for every single design. | Extract and cache `Sushi4` / `arm2` MSA fields once per cycle before generating per-design AF3 JSONs (`~5.5 min` saved per run). |

---

## 4. Two-Stage Execution Matrix & Single-A100 Budget (`~2.0–2.2 h`)

### Stage A — Track 2A: MC1 Lead Rescue & Mid-Run Checkpoint (`~40 min`, 1× A100 80GB)
- **Inputs (`4` MC1 Leads):** `b_a3g0f_stem_fuc_bb05_s2_2`, `a_a4g2f_stem_nofuc_bb02_s1_1`, `a_a4g2f_stem_fuc_bb02_s1_2`, `a_a3g0f_stem_fuc_bb02_s1_1`.
- **Protocol:**
  1. **Baseline Full Physics & Safety Audit:** Run `tmol 0.2.0` relax + `ΔE_tmol` + Python `SC` + `Oracle 4` (`{A1G0F, A3G0F, A4G2F, A3G0}` `AF3`) + `ReGlyco` + `Oracle 5` (monomer AF3, `arm2` glyco AF3, 4-model intact clash via `n624_v2.eval_intact_clashes`, `N523` & `N767` `A3G0F` AF3 decoys; optional `Chai-1` `Apache-2.0` finalist check).
  2. **2-Cycle `AF3 <-> LigandMPNN` Polish (`run2_polish`):** Seeded directly from `arm2`-clash-free holo AF3 poses of all 4 leads (`4` sequences/lead/cycle), testing both pocket-preserved exterior `SolubleMPNN` redesign (`> 6 Å`) and full-sequence `LigandMPNN` (`Butcher 2025`, explicitly on `b_a3g0f_stem_fuc_bb05_s2_2`) -> post-`tmol` rescoring + `Oracle 2/4/5`.
- **Mid-Run Checkpoint (`~40 min` Decision Gate):** Verify within ~40 minutes whether `b_a3g0f_stem_fuc_bb05_s2_2` (`0.62` glyco / `+0.27 Δ`) and the `3` `A_rfd4` leads survive `Oracle 5` (`arm2` intact + `N523`/`N767` off-site selectivity) and gain `glyco_ipSAE_min`, `SC`, and `ΔE_tmol` under 2-cycle polish before launching Track 2B.

### Stage B — Track 2B: Fresh `60`-BB RFD4-Heavy Composite-Epitope Campaign (`~1.3–1.5 h`, 1× A100 80GB)
- **Backbone Budget (`60` BBs, `BoltzGen` discarded & reallocated to `RFD4`):**
  - `25` `Arm A RFD4` **`high/midpeak`** plain (`180` passes concentrating depth on steps `20–35` where H-bond/pocket geometry commits; `~21.5 s/BB`, `~9 min`).
  - `25` `Arm A RFD4` **`high/midpeak`** + **zero-oracle step-30 clean-prediction H-bond/clash beam search** (`use_clean_prediction=true`, `n_branch=2, beam_width=2`, `native` backend, PLIP H-bond + clash criteria, `~43 s/BB`, `~18 min`; direct A/B vs plain `high/midpeak`).
  - `10` `Arm B RFD3` (`rc-foundry==0.2.0`, `~8 min`, diversity control).
  - *(Explicit Guards: `Arm C BoltzGen` & `Boltz-2` **discarded**; **Do NOT** run oracle-in-the-loop AF2/AF3/OF3 search inside `RFD4` — `8–11×` worse clusters/GPU-h and unsupported on `work`.)*
- **Target & Epitope Conditioning:** Split cleanly `50/50` `STEM_NOFUC` vs `STEM_FUC` per arm across low-energy `ReGlyco`/`AF3` conformers of `arm2 + A3G0F` and `arm2 + A4G2F`.
  - **Composite Hotspots:** `3–5` `Sushi4` rim residues flanking `N624` (`~70–80%` anchor) + `2–4` proximal stem glycan contacts (`NAG1 ± FUC - NAG2 - BMA`); bare floor (`623/626–628`) excluded from hotspots; `ReGlyco` guards outer-arm clashes natively.
- **Sequence & Tightened Polish Funnel (`~1.3–1.5 h`):**
  - **Cycle 1 (`~180` seqs, `3`/BB):** Strict `0 Cys / 0 Pro / 0 sequon / Ala <= 0.25`. `Arm A` (`LigandMPNN`), `Arm B RFD3` (**controlled head-to-head**: full-sequence `LigandMPNN` vs pocket-preserved `SolubleMPNN` exterior).
  - **Cycle-1 Scoring & Tightened Funnel Gate:** Paired `AF3` Oracle 1 (glyco `Sushi4`) & Oracle 2 (bare `Sushi4`) first; require **`ΔipTM >= +0.15`** to enter `tmol 0.2.0` relax + Python `SC` + `ΔE_tmol` + Oracle 4/5 (`~1.3–1.5 h` total Track 2B).
  - **Cycle-2 Polish (top `ΔipTM >= +0.15` `arm2`-clean poses × `4` seqs):** Two cycles of `AF3 <-> LigandMPNN` (continuing full-seq `LigandMPNN` on `RFD3` vs pocket-preserved polish comparison) -> `tmol 0.2.0` relax + `SC` + Oracle 4 (`{A1G0F, A3G0F, A4G2F, A3G0}` `AF3`) + `ReGlyco` + Oracle 5 (`arm2` AF3, 4-model intact clash, `N523`/`N767` AF3 decoys, monomer AF3, `His6` placement check; optional `Chai-1` `Apache-2.0` finalist concordance).

| Stage | Sub-Tasks | Estimated Single-A100 Wall Time |
|---|---|---:|
| **Track 2A** | Baseline `tmol`/`SC`/O4/O5 + 2-cycle `AF3 <-> LigandMPNN` polish on `4` MC1 leads (no `Boltz-2`) | **`~40 min`** |
| **Mid-Run Gate** | Inspect `Track 2A` TSV + verify `Oracle 5` & polish lift before committing Track 2B | Checkpoint Gate (`< 5 min`) |
| **Track 2B** | `60` BBs (`25` RFD4 plain + `25` RFD4 beam + `10` RFD3) -> `~180` O1/O2 AF3 -> `ΔipTM >= +0.15` funnel -> `tmol`/SC/polish/O4/O5/`His6` | **`~1.3–1.5 h`** |
| **Total Run 2** | **End-to-End Track 2A + Track 2B (MSA cached `-5.5 min/run`; `BoltzGen` & `Boltz-2` dropped)** | **`~2.0–2.2 h`** |

---

## 5. Negative Controls & Pan-Glyco / Off-Site Counter-Screening

Every shortlisted candidate must pass all five negative-control layers before ranking:
1. **Paired Bare `Sushi4` Counter-Screen (`Oracle 2`, `Δ` Assay Selectivity):** Moderate bare affinity is allowed **only** if glycan engagement delivers a clear assay-usable uplift (`ΔipTM >= +0.20` OR `[bare_ipTM <= 0.45 and glyco_ipTM >= 0.65]`, `ΔipSAE_total >= +0.15`, `ΔipSAE_min >= +0.15`, and `ΔE_tmol <= -8.0 REU` for Tier-1). Polypeptide-only binders (`ΔipTM < +0.15` or `glycan_hbonds_35 < 2`) are rejected regardless of raw `glyco_ipTM`.
2. **Off-Site Factor C Glycan Decoys (`N523` `A3G0F` & `N767` `A3G0F`):** Tested in AF3 (`Oracle 5`) to prove Factor C **`N624` site specificity** rather than generic carbohydrate stickiness (`N523_decoy_ipTM <= 0.35`, `N767_decoy_ipTM <= 0.35` for Tier-1; `<= 0.40` for Tier-2).
3. **Intact Proenzyme Multi-Domain Steric Guard (`n624_v2.eval_intact_clashes`):** Superposition onto all available intact/multi-domain Factor C reference models (`af3_full`, `af3_ctld`, `boltz_ctld`, `af3_s4s5`, `chai_ctld`) plus `arm2` (`436–650`) glyco competition AF3 (`intact_clash_ok == 1`, `arm2_glyco_ipTM >= 0.50`).
4. **Monomer Fold & Standardized `His6`-Tag Check:** Untagged and tagged monomers (`N_his` `MGSHHHHHHGS-` or `C_his` `-GSHHHHHH`, maintaining `0 Cys / 0 Pro / 0 N-X-S/T`) must fold cleanly (`mono_plddt >= 80`, `mono_rmsd <= 2.0 Å`) without His-tag fold-back or `N624` displacement (`histag_pass == 1`).
5. **Wet-Lab Matched `-ctl` Interface-Scrambled Controls (`1:1` per Wet-Lab Pick):** Generated strictly for final picks prior to handover; verified to fold as monomers (`mono_plddt >= 80`, `mono_rmsd <= 2.0 Å`) with binding ablated (`glyco_ipTM <= 0.35`, `bare_ipTM <= 0.35`), inheriting the exact winning `His6` tag orientation.

---

## 6. Hard Gates, Tiered Ranking & Go/No-Go Criteria for Full Production

### 6.1 Run-2 Quantitative Pass Gates (Tier-1 vs Tier-2)

| Gate Dimension | Metric | **Tier-1: Wet-Lab Ready** | **Tier-2: Promising `Δ` Lead (Polish Target)** | Notes / Reference |
|---|---|---|---|---|
| **Sequence Hygiene** | `Cys`, `Pro`, `N-X-S/T`, `Ala` | `0 Cys, 0 Pro, 0 sequon, Ala <= 0.25` | `0 Cys, 0 Pro, 0 sequon, Ala <= 0.25` | Hard pre-AF3 gate across **all** arms (incl. `RFD4`) |
| **Post-`tmol` Stereo** | `glyco_stereo_ok` | **`1`** | **`1`** | Link lengths/angles + signed `C1` anomer (`β` NAG/BMA/GAL, `α` MAN/FUC) + Cremer–Pople `(Q, θ)` |
| **Composite Affinity** | `glyco_ipTM` / `ipSAE_total` | `>= 0.60` / `>= 0.45` | `>= 0.55` / `>= 0.35` | Holo `Sushi4` + glycan AF3 |
| **Overath PPI Quality** | `glyco_ipSAE_min` / `SC` | **`>= 0.50`** / **`>= 0.62`** | **`>= 0.40`** (if `Δ` strong) / `>= 0.58` | Overath 2025 (`0.61` bonus); calibrated Python `SC` |
| **Composite Rim Anchor** | `sushi4_rim_residues` | **`6..14`** residues | **`5..16`** residues | Replaces MC1 `2–4` ceiling |
| **Holo Pose Fidelity** | `glyco_core_rmsd` | `<= 2.5 Å` (Cycle-2 pose) | `<= 3.0 Å` (or convergent Cycle-2) | Against Cycle-2 polished pose |
| **Assay-Usable `Δ` (Confidence)** | `ΔipTM` / `ΔipSAE_total` | **`ΔipTM >= +0.20`** (or `bare<=0.45 & glyco>=0.65`) & **`ΔipSAE_total >= +0.15`** (`ΔipSAE_min >= +0.15`) | **`ΔipTM >= +0.20`** & **`ΔipSAE_total >= +0.12`** | Glyco minus paired bare `Sushi4` |
| **Assay-Usable `Δ` (Physics)** | `ΔE_tmol` | **`<= -8.0 REU`** | **`<= -5.0 REU`** | `tmol 0.2.0` (`E_int_glyco - E_int_bare`) |
| **Direct Glycan Contacts** | `glycan_contacts_45` / `n_sugars` / `hbonds_35` / `unsat` | `>= 8` / `>= 2` / `>= 2` / `<= 2` | `>= 6` / `>= 2` / `>= 2` / `<= 3` | Stem contacts & directed H-bonds |
| **Outer-Arm Clearance** | `ReGlyco v2_frac17` | **`<= 0.30`** (coupled w/ `c45 >= 8`) | **`<= 0.35`** (coupled w/ `c45 >= 6`) | Singh & Fadda (`2026`) non-inverted rule |
| **Pan-Glycoform Breadth (`O4`)** | `{A1G0F, A3G0F, A4G2F, A3G0}` | **`>= 2/4` passing, strictly incl. `A3G0`** | `>= 2/4` or `A3G0` retained (`>= 0.45`) | Prevents fucose-only trap |
| **Optional Cross-Oracle (`O3`)** | `Chai-1` (`Apache-2.0`, finalists only) | Optional finalist concordance check (`Boltz-2` discarded) | Optional finalist concordance check | `AF3` is primary for Oracles 1/2/4/5 |
| **Intact, Off-Site, Monomer, Tag (`O5`)** | `arm2_glyco_ipTM`, `N523`/`N767`, `intact_clash_ok`, `mono_pLDDT`/`rmsd`, `His6` | `arm2 >= 0.50`, `N523/N767 <= 0.35`, `intact == 1`, `pLDDT >= 80`, `rmsd <= 2.0 Å`, `histag == 1` | `arm2 >= 0.45`, `N523/N767 <= 0.40`, `intact == 1`, `pLDDT >= 80` | Multi-domain intact + site-selective + tag-safe |
| **Secondary Bonus (Non-Gating)** | `ch_pi_contacts` / `ipSAE_min >= 0.61` / `4/4` breadth | Tie-breaker ranking weight only | Tie-breaker ranking weight only | Never rejects Tier-1/Tier-2 H-bond hits |

### 6.2 Go / No-Go Criteria for Full Production (`>= 500` Backbones)
Decided strictly on **independent `parent_backbone_id` yield** across Track 2A + Track 2B:
- **GO (`>= 500` BBs Approved):** `>= 2` independent `parent_backbone_id` **Tier-1** winners (OR `>= 3` independent `parent_backbone_id` combined Tier-1/Tier-2 leads with `>= 1` `Oracle 5`-clean Tier-1) **AND** a clear empirical arm/sequence-track advantage (`RFD4 plain` vs `RFD4 step-30 beam` vs `RFD3`; `LigandMPNN-full` vs `Pocket-Fixed Hybrid`) — production allocates `>= 80%` of the `>= 500`-BB budget to the top 1–2 empirical generator × sequence combinations.
- **CONDITIONAL GO / TARGETED TUNE (Do Not Launch `>= 500` BBs Yet):** `0` Tier-1 winners, **but** `>= 2` independent `parent_backbone_id` Tier-2 leads achieving `ΔipTM >= +0.20` or `ΔE_tmol <= -8.0 REU` that miss solely on `SC`/`ipSAE_min`/`His6` — run one focused Cycle-3 `AF3 <-> LigandMPNN` polish + linker/rim tune (`<= 1 h`) before deciding `>= 500` BBs.
- **NO-GO / ARCHITECTURAL REDESIGN:** `0` Tier-1 and `<= 1` Tier-2 across all `64` backbones (`4` MC1 + `60` MC2), OR systematic `N523`/`N767` off-site failure (`> 50%` of `Δ` hits cross-react) / inability to achieve negative `ΔE_tmol` — halt large-scale GPU spend and reassess target-construct presentation or ligand conditioning.

---

## 7. Dry-Run & Pre-Launch Validation Protocol

No GPU production wave may start until all three sequential verification steps pass:
1. **Local Static, Schema & Privacy Gate (Pre-Sync):**
   - `python3 agents/platinum-director/tools/check_sci_spec.py glyco_binders/docs/N624_glyco_mc2_plan.md` -> **`PASS`**.
   - `python3 agents/argon-reviewer/tools/argon_audit.py --check-privacy` -> **`PASS`** (`0` sequence, MS, IP, hostname, or bare `/tmp` leaks).
   - `pytest tests/test_n624_glyco_bench.py tests/test_n624_glyco_physics.py` -> **`PASS`** after `Neon` commits Run-2 patches (`BoltzGen` & `Boltz-2` patches omitted).
2. **Server Mini Smoke Dry Run (Pre-Track 2A — User-Authorized `2026-11-24 UTC`):**
   - Check shared GPU state (`nvidia-smi`), and run a **`~8 min` smoke pass** (`2` BB/arm across `RFD4` plain, `RFD4` step-30 beam, and `RFD3`; **no `BoltzGen`, no `Boltz-2`**) through `AF3`, `tmol 0.2.0`, pure-Python `SC`, `ReGlyco`, and `Oracle 5` (`1` candidate) to verify zero runtime/schema/linker regressions.
   - *User gave `"go"` (`2026-11-24 UTC`) for Run-2 patches -> `pytest` -> `~8 min` smoke dry run -> **Track 2A (`~40 min`) checkpoint** (stop before Track 2B pending Track 2A results; `>= 500`-BB production still requires separate explicit sign-off).*
3. **Two-Stage Gate Check:** Review `Track 2A (~40 min)` rescue results before committing `Track 2B (~1.3–1.5 h)` full compute, and require explicit `Argon` cell-by-cell audit on `mc2_master.tsv` + `STAGE2_MC2_REPORT.md` before `>= 500`-BB production sign-off.
