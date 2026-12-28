# Wave 10 Batch-1 Heterobivalent Fusion & Attenuation Spec (`WT_LECTIN-Gal3C-C173S x V3B_S4S5`)

**Author:** Platinum (`Pt`, Protein Design Scientific Director) | **Date:** `2026-11-27` | **Campaign:** `N624-G01` (Factor C `P28175`)
**Trigger & Locked Modules:**
- **M1 (LOCKED):** `WT_LECTIN-Gal3C-C173S` (`PDB 9GF1`, `LGALS3 113–250`, `138 aa`, `0` Cys, `9` native Pro under approved `WT_LECTIN-*` waiver, `0` sequons) — verified in Option M1-A (`b2cd538`) at `glyco_ipTM = 0.85`, `bare = 0.12` (`Δ = +0.73`), `apo_pLDDT = 95.04`, `full994 = 0.45`, `0` clashes; calibrated in-silico `-ctl` `WT_LECTIN-Gal3C-C173S-7A_ctl` (`glyco_ipTM = 0.05`, `apo_pLDDT = 83.41`, `0` contacts).
- **M2 Target Rigidity (PROVEN):** Track A-v3B Step-0 Router (`cec7537`, `87 s`) locked **`ACTIVE_ARM = V3B_S4S5`** (`Pocket #4` on disulfide-complete `Sushi4+Sushi5 549..726`, cut before `C727–C860`): `549..726` `s4_s5c_ca_rmsd = 0.5083 A` (`16/16` recall, `pLDDT 83.26`); `411..726` (with CTLD) `s4_s5c_ca_rmsd = 0.6711 A` (`16/16` recall, `pLDDT 80.15`).
- **Hard Guardrails:** Stage-1 `N624-B02` FROZEN; `0 Cys / 0 Pro / 0 sequon` on ALL *de novo* M2 rungs + linkers (exact `9` native Pro on `WT_LECTIN-Gal3C-*` strictly segregated); NEVER rank attenuation rungs by `AF3 ipTM`; NEVER use `>= 15 aa` linkers; NEVER hold two `AF3HotRunner` instances on A100 simultaneously; all server temps in `<DATA_ROOT>/tmp`.

---

## Executive Spec (1-Line Recommendation)

**DEFAULT PICK:** Pair **`WT_LECTIN-Gal3C-C173S`** (with **mandatory chimeric `Gal3C` A3M MSA padding**, fixing the `51.54`-pLDDT single-seq collapse from `wave10_linked_scout`) to **top `<= 2` distinct-backbone `V3B_S4S5` M2 anchors** attenuated via a **4-rung `StaB-ddG + ThermoMPNN-D + tmol 0.2.0` ladder (`R0_WT, R1_mild, R2_mid, R3_weak` + `R5_ctl`)**, using a **polarity-aware closed-loop `±2 aa` linker controller** (`L4–L8` for `M2–L–Gal3C` to offset `Gal3C`'s native `10-aa` N-terminal stalk; `L6–L12` for `Gal3C–L–M2`), validated across the **rigid `549..726` / `411..726` dual-glycan (`N523+N624`) + `full994` ladder** with **matched double-null & single-arm ablation controls** in `<= 35 min` on `work`.

---

## 1. Construct Orientation, Chimeric MSA Fix & Closed-Loop `±2 aa` Linker Controller

### 1.1 Critical Bug Fix from `wave10_linked_scout` (Mandatory Chimeric `Gal3C` MSA)
- **Root Cause Found (`wave10_linked_scout/linked_scout_closed_loop.tsv:5`):** `04_WT_Gal3C__L6__s02_033` collapsed to **`apo_pLDDT = 51.54`** (`dual_iptm = 0.05`, `m1_n624_gly_c45 = 6`) because `n624_wave10_linked_scout.py:232` passed single-sequence `unpairedMsa` (`>B\n{fseq}\n`) without `wt_gal3c_c173s_data.json`. Natural human `Gal3C` requires its MSA (`apo_pLDDT = 95.04`, `glyco_ipTM = 0.85` in `wave10_m1_a`).
- **Mandatory Helper (`build_chimeric_fusion_msa_fields`):** For EVERY fusion chain `B` (`len = L_total`, `Gal3C` occupying 1-based `[m1_start, m1_end]`):
  - Query row (record `0`): full fusion sequence `fseq` (exact length `L_total`).
  - Homolog rows (`1..K`) from `wt_gal3c_c173s_data.json` (or the 7-column `'-'`-masked A3M from `n624_wave10_m1_a.mask_gal3c_7a_msa_payload` when `is_gal3c_7a_ctl=True`): pad left with `'-' * (m1_start - 1)` and right with `'-' * (L_total - m1_end)` across match columns, preserving lowercase insertions inside `Gal3C` (`m2` and `linker` remain strictly single-sequence gaps `'-'`).
  - **`templates = []` ALWAYS** (prevents WT template override on `7A_ctl` while `WT_Gal3C` folds cleanly to `95.0` pLDDT on MSA alone).

### 1.2 Polarity & `Gal3C` Terminus Asymmetry (Native `10-aa` N-Tail vs Rigid C-Strand)
In native `Gal3C-C173S` (`138 aa`), both termini exit on the convex `F`-sheet back face (`~22–26 A` from `W181/R186`), **but with asymmetric flexibility**:
- **N-terminus (`L113–P122`, res `1–10` = `LIVPYNLPLP`):** Native **`~10-aa` flexible stalk** (`~25–30 A` reach before strand `F1`).
- **C-terminus (`I250`, res `138`):** Terminates rigidly at the end of strand `F1` (**`0` flexible tail**).

Therefore, fusion polarity follows `V3B_S4S5` M2's directed terminus (`best_fusion_term`, which faces `N624` at `d_term_n624_glycent <= 28.0 A` and away from `N523` at `d_term_n523_ca >= 32.0 A`) with **asymmetric linker bounds** (strictly `< 15 aa` always, `0 Cys / 0 Pro / 0 sequon`):

| M2 `best_fusion_term` | Topology (`N -> C`) | Native `Gal3C` Stalk at Junction | Starting Linker (`iter 0`) | Allowed Closed-Loop Grid (`CLOSED_LOOP_LINKERS`) | Hard Ceiling (Guards `N523` Roaming) |
|---|---|---:|---|---|---:|
| **`N`** (M2 N-term faces `N624`) | **`[WT_Gal3C]–[linker]–[M2]`** | `0 aa` (`I250` rigid strand) | `L6_GGGSGS` (`d <= 22 A`) or `L8_GGGSGGGS` (`d > 22 A`) | `{4: GGSG, 6: GGGSGS, 8: GGGSGGGS, 10: GGGGSGGGGS, 12: GGGGSGGGSGGS}` | **`<= 12 aa`** |
| **`C`** (M2 C-term faces `N624`) | **`[M2]–[linker]–[WT_Gal3C]`** | `~10 aa` (`L113–P122` tail!) | **`L4_GGSG`** (`d <= 22 A`) or **`L6_GGGSGS`** (`d > 22 A`) | `{4: GGSG, 6: GGGSGS, 8: GGGSGGGS}` (10 aa ONLY if `stretch > 0.85` & `n523 == 0`) | **`<= 8 aa`** (effective `~18 aa` w/ stalk!) |

*(For `His6` wet-lab verification, always place `HHHHHH` on the **distal** free terminus away from the linker, verifying `0` change in `dual_engagement_ok` and `full_bare_clash_3A == 0`.)*

### 1.3 Closed-Loop `±2 aa` AF3 Linker Controller Rules (`max_loop_iters = 3` per parent)
At each step `L` (starting on `R2_mid` for each of the top `<= 2` distinct-BB M2 winners):
1. Run `apo_fusion` (`bkt 256`, `4 s`) and `s4s5_n624_a3g3f` (`549..726 + N624 A3G3F`, `bkt 768`, `28 s`).
2. **Fast Gated Dual-Check:** ONLY if `s4s5_n624_a3g3f` achieves `m2_s4_c45 >= 10`, `m2_s5c_c45 >= 6`, and `m1_n624_gly_c45 >= 15`, immediately run `ctlds4s5_dual_n523_n624` (`411..726 + N523 + N624 A3G3F`, `bkt 1024`, `55 s`) to measure `fusion_n523_gly_c45` and `fusion_ctld_c45`.
3. **Deterministic State Machine (`decide_next_linker_length`, priority order):**
   - **Rule 1 (`fusion_n523_gly_c45 > 0`):** `L_next = L - 2` (`shrink_n523_roam` — highest priority!).
   - **Rule 2 (`apo_intra_domain_contacts > 10`):** `L_next = L + 2` (`grow_apo_collapse`).
   - **Rule 3 (`dual_engagement_ok == 0` OR `stretch_frac > 0.85`):** `L_next = L + 2` (`grow_strain_or_unengaged`, where `dual_engagement_ok = int(m2_s4_c45 >= 10 and m2_s5c_c45 >= 6 and m1_n624_gly_c45 >= 15 and fusion_n523_gly_c45 == 0 and fusion_ctld_c45 == 0)`).
   - **Rule 4 (`dual_engagement_ok == 1` & `apo_noncollapse_ok == 1` & `stretch_frac <= 0.85`):** `L_next = L - 2` (`probe_tighter_avidity` — shorter tether maximizes `C_eff` and minimizes `N523` cross-reach!).
   - **Stop:** If `L_next` is outside polarity `[min_len, max_len]` or already in `visited`, converge and pick shortest `L*` with `dual_engagement_ok == 1` & `apo_noncollapse_ok == 1` & `full_bare_clash_3A == 0`.
   - **Note:** `dual_m1_prot_c45` on glyco complexes is **diagnostic-only** (wet-lab-first decision `2026-11-27`); non-specific `M1` sticking is instead strictly gated on `s4s5_bare` (`bare_m1_prot_c45 <= 10`).

---

## 2. Target Evaluation Ladder, Token Budgets & Matched Control Matrix

For `L_fusion = 138 (Gal3C) + 4..12 (linker) + 70..90 (M2) = 212–240 aa` (all MSAs sliced from `full_bare_data.json`, zero unpaired Cys, chimeric `Gal3C` MSA on chain `B`):

| Step / State ID | Factor C Target Span (fb 1-based, Disulfides) | Glycan Anchor(s) (`12-sugar A3G3F` = `146` tok each) | Exact Token Budget (`L_fus <= 240`) | AF3 Bucket | Est. Time / Job (A100) | Scientific Purpose & Pass Requirement |
|---|---|---|---|---:|---:|---|
| **`apo_fusion`** | None (`chain B` alone) | None | `212–240` | **`256`** | `~4 s` | `apo_intra_domain_contacts <= 10`, `apo_m1_pLDDT >= 80`, `apo_m2_pLDDT >= 75` |
| **`homodimer_fusion`** | None (`2 x chain B`) | None | `424–480` | **`512`** | `~11 s` | `homodimer_ipTM < 0.25` (SEC-MALS monomer hygiene) |
| **`s4s5_bare`** | `549..726` (`178 aa`, `4` SS) | None (BARE) | `390–418` | **`512`** | `~11 s` | Bare AND-gate check: M2 anchors (`m2_s4 >= 10, m2_s5c >= 6`), **`M1` does NOT stick (`bare_m1_prot_c45 <= 10`)** |
| **`s4s5_n624_a3g3f`** | `549..726` (`178 aa`, `4` SS) | `N624` at pos **`51`** (`C..N`) | `536–564` | **`768`** | `~28 s` | Primary ternary glyco complex (`2–3` seeds): `m2_s4 >= 10`, `m2_s5c >= 6`, `m1_n624_gly >= 15`, `gly_ipTM_m1 >= 0.60`, `fb3 == 0` |
| **`ctlds4s5_n624_a3g3f`** | `411..726` (`316 aa`, `7` SS) | `N624` at pos **`189`** (`C..N`) | `674–702` | **`768`** | `~28 s` | CTLD resistance WITH glycan: **`fusion_ctld_c45 == 0`**, `m2_s4s5` + `m1_n624` intact |
| **`ctlds4s5_n523_only`** | `411..726` (`316 aa`, `7` SS) | `N523` ONLY at pos **`88`** (`C..N`; `N624` bare!) | `674–702` | **`768`** | `~28 s` | Off-site decoy test: **`fusion_n523_gly_c45 == 0`** (tethered `M1` cannot jump to `N523` when `N624` is bare!) |
| **`ctlds4s5_dual_n523_n624`** | `411..726` (`316 aa`, `7` SS) | **`N523` (`88`, `C..N`) + `N624` (`189`, `O..Z`)** | `820–848` | **`1024`** | `~55 s` | **Wave-9 Killer Assay (`3` seeds on top passers):** `dual_engagement_ok == 1`, **`fusion_n523_gly_c45 == 0`**, **`fusion_ctld_c45 == 0`**, `fb3 == 0` |
| **`full994_n624_a3g3f`** | `1..994` (`994 aa`, mature Factor C) | `N624` at pos **`599`** (`C..N`) | `1,352–1,380` | **`1536`** | `~115 s` | Final whole-enzyme check (`1` seed on top `<= 2` champions, **separate `AF3HotRunner` after teardown!**): `full994_clash_3A == 0`, `m1_n624 >= 15`, `m2_s4s5 >= 16` |

*(Note on `ipTM` extraction: ALWAYS compute BOTH `chain_pair_iptm[B][A]` [`prot_ipTM`] AND `max(chain_pair_iptm[B][sugar_chain])` / `mean(top-3 bound sugars)` [`m1_glyco_ipTM`], avoiding the `1/13` `chain_iptm[1]` dilution bug! Full `full_bare_model.cif` clash `< 3.0 A` is ALSO evaluated by Kabsch-aligning `Sushi4+Sushi5_core (138 CAs)` on EVERY `549..726` / `411..726` prediction.)*

### 2.1 Matched Double-Arm & Single-Arm Controls + Wet-Lab `R186S` Mapping
Run all `3` matched controls per top parent (with the exact same optimal linker `L*` and polarity):

| Control ID | Construct (`M1` x `M2`) | Chain-B MSA Mode | Role & Expected AF3 Outcome | Wet-Lab Equivalent (BLI / SPR) |
|---|---|---|---|---|
| **`*_ctl_double_null`** (`is_ctl=1`) | **`[Gal3C-7A_ctl]–[L*]–[M2_R5_ctl]`** | 7-col `'-'` masked A3M, `templates=[]` | **Double-null baseline (`ASSAY_INVALID` if fails):** `dual_iptm < 0.35`, `m2_s4s5_c45 == 0`, `m1_n624_gly_c45 == 0`, `dual_engagement_ok == 0` | **`[Gal3C-C173S/R186S]–[L*]–[M2_R5_ctl]`** (zero binding to bare or glycosylated Factor C) |
| **`*_ctl_m1_dead`** (`control_type=arm_ablation_m1`) | **`[Gal3C-7A_ctl]–[L*]–[M2_R2]`** | 7-col `'-'` masked A3M, `templates=[]` | **M1-ablated control (measures M2-only bare background & proves M1 drives glyco gain):** `m2_s4s5_c45 >= 16` preserved, **`m1_n624_gly_c45 == 0`**, `m1_glyco_ipTM < 0.25`, `dual_engagement_ok == 0` | **`[Gal3C-C173S/R186S]–[L*]–[M2_R2]`** + **`50 mM` lactose washout** on live fusion (measures bare/glycan-free `K_D` of M2 arm alone!) |
| **`*_ctl_m2_dead`** (`control_type=arm_ablation_m2`) | **`[Gal3C-WT]–[L*]–[M2_R5_ctl]`** | WT `Gal3C` A3M, `templates=[]` | **M2-ablated control (proves M2 drives site-anchoring & `N624`-vs-`N523` selectivity):** **`m2_s4s5_c45 == 0`**, `dual_engagement_ok == 0` (`Gal3C` alone may drift to `N523` or detach!) | **`[Gal3C-C173S]–[L*]–[M2_R5_ctl]`** (weak `~60–150 µM` monomer affinity, no avidity gain on `N624`) |

---

## 3. M2 Affinity Attenuation Ladder (4 Rungs + `R5_ctl`; NEVER Rank by AF3 ipTM!)

Per `WAVE10_MULTIVALENT_PLAN.md §4` and `docs/tool_dossiers/{stab_ddg,thermompnnd}.md`, design tight first (`V3B_S4S5` `R0_WT`), then attenuate top-down on the **`M2 (chain A, 1..L) + Sushi4+Sushi5 (chain B, 1..178 = fb 549..726, HETATM stripped)`** AF3 complex:

1. **Candidate Enumeration (`0 Cys / 0 Pro / 0 sequon`):**
   - Select ONLY **peripheral interface rim residues** on M2 (`0.15 <= RASA_complex <= 0.50`, `1 <= target_contacts_4.5A <= 2`, `min_dist_A3G3F >= 6.0 A`) — NEVER mutate hydrophobic core (`RASA < 0.15`) or `N624`-adjacent residues.
   - Enumerate single `X -> A/S/Q/N` mutants (`<= 32`) + non-clashing double mutants (`CA–CA >= 5.0 A`, `<= 32`), plus `2` **StaB-ddG sign-calibration rows** (`1` buried core hotspot `-> A`, expect `> +2.0`; `1` distal surface `-> A`, expect `0.0 ± 0.3`).
2. **Orthogonal Energy Voters (`~1.0 min` total for `2` WT parents):**
   - **Fold stability gate (`ThermoMPNN-D`):** `v2_ssm.py --mode single --chains A --threshold 100` on apo M2 PDB (`1..L`). Enforce **`ddG_fold <= +0.5 kcal/mol`** for singles and additive **`sum(ddG_fold) <= +1.0 kcal/mol`** (each constituent `<= +0.5`) for doubles!
   - **Binding attenuation voters (`StaB-ddG` + `tmol 0.2.0`):**
     - `StaB-ddG` (`model_ckpts/stabddg.pt`, list mode `--pdb_dict_cache_name ""`, `--mc_samples 20`, `--trials 5`, `--noise_level 0.1`, chains `A_B`; **positive = weaker binding**, verified by the `2` sign-calibration rows!).
     - `tmol 0.2.0` (`pack_shell + relax_shell + score_block_pair` in `rfd4` env -> `tmol_delta_dE_bind`, positive = weaker binding).
     - Require **rank concordance** between `StaB-ddG` mean and `tmol_delta_dE_bind` (`Spearman >= 0.40` across fold-passing mutants, or both positive on chosen rungs; treat differences `< trial_sd` as ties).
3. **4-Rung Batch-1 Selection Table + Binary AF3 Pose Gate:**

| Rung | Mutation Scope | `StaB-ddG` Ordering Bin (kcal/mol, pos = weaker) | `ThermoMPNN-D` Fold Gate | Target Wet-Lab `K_D` Shift (vs `R0`) | Binary AF3 Pose Gate (`549..726` bare, `bkt 384`, `6 s`) — **NEVER USED TO RANK!** | Batch-1 Fusion Role |
|---|---|---:|---:|---|---|---|
| **`R0_WT`** | Wild-type M2 | `0.0` | `0.0` | `1×` (tight ref) | Reference pose (`RMSD = 0.0 A`) | Reference monomer (+ optional tight fusion) |
| **`R1_mild`** | `1` rim mut | `+1.0 to +2.0` | `<= +0.5` | `~5–30×` | `CA_RMSD_to_R0 <= 1.5 A`, `m2_s4 >= 8`, `m2_s5c >= 5` | Wet-lab monomer ladder + backup fusion |
| **`R2_mid`** | `1` or `2` rim muts | `+2.0 to +3.2` | `<= +0.5` (`<= +1.0` dbl) | `~30–200×` | `CA_RMSD_to_R0 <= 1.5 A`, `m2_s4 >= 8`, `m2_s5c >= 5` | **PRIMARY Batch-1 fusion arm** (closed-loop linker opt) |
| **`R3_weak`** | `2` rim muts (`CA>=5 A`) | `+3.2 to +4.5` | `<= +1.0` (each `<= +0.5`) | `~200–2,000×` | `CA_RMSD_to_R0 <= 1.5 A`, `m2_s4 >= 8`, `m2_s5c >= 5` | **CO-PRIMARY Batch-1 fusion arm** (guards against nM `R0`!) |
| **`R5_ctl`** | `4–6` buried core contacts `-> A/S/Q/E` | n/a | `0/0/0` hygiene | Loss of binding | **`s4s5_bare_ipTM < 0.35`, `m2_s4s5_c45 == 0`** | Mandatory `-ctl` monomer & fusion control |

---

## 4. Exact `<= 35 min` Dry-Run Pipeline & `argon_audit.py` Gates

**Run ID:** `2026-11-27_n624_wave10_batch1_fusion` | **Script:** `scripts/design/n624_wave10_batch1_fusion.py`

### 4.1 Stage-by-Stage Wall-Clock Budget (`work` A100-80GB, `ALLOW_COEXIST_MD=1`)
- **Stage F0 — M2 Attenuation Ladder (`~2.0 min`):** Top `<= 2` distinct-BB `V3B_S4S5` M2 passers -> `ThermoMPNN-D` + `StaB-ddG` + `tmol` -> pick `R0, R1, R2, R3, R5_ctl` -> `8` AF3 pose checks (`549..726` bare, `bkt 384`). **Breaker:** Require `>= 1` parent with `R2_mid`, `R3_weak` pose-preserved (`RMSD <= 1.5 A`) AND `R5_ctl < 0.35`.
- **Stage F1 — Closed-Loop `±2 aa` Linker Controller (`~7.5 min`):** Single `AF3HotRunner` (`buckets=(256, 512, 768, 1024)`), chimeric `Gal3C` MSA on `[Gal3C-WT x R2_mid]` for `<= 2` distinct-BB parents (`max_loop_iters = 3` -> `<= 6` steps total on `apo + s4s5_n624 + gated ctlds4s5_dual`). **Breaker:** Require `>= 1` parent achieving `dual_engagement_ok == 1` & `apo_noncollapse_ok == 1` & `full_bare_clash_3A == 0` at `L* <= cap` (else `ROUND_FAILED`, stop!).
- **Stage F2 — Full Target Ladder & 3-Control Calibration (`~17.8 min`):** On `<= 4` primary candidates (`2` BBs × `R2_mid, R3_weak` at `L*`) + `3` matched controls (`double_null`, `m1_dead`, `m2_dead`):
  - `apo` (`256`), `homodimer` (`512`), `s4s5_bare` (`512`), `s4s5_n624_a3g3f` (`768`, `2` seeds), `ctlds4s5_n624_a3g3f` (`768`, `1` seed), `ctlds4s5_n523_only` (`768`, `1` seed), `ctlds4s5_dual_n523_n624` (`1024`, `3` seeds on top `<= 2` distinct-BB passers, `1` seed on controls), plus C-term `His6` check (`768`, `1` seed) on top `<= 2` passers.
- **Stage F3 — Whole-Enzyme `full994_n624_a3g3f` (`~4.5 min`):** Tear down first `AF3HotRunner` (`del runner; gc.collect()`), spin up `buckets=(1280, 1536)`, run `1`-seed `full994_n624_a3g3f` on top `<= 2` distinct-BB champions (`2 × ~115 s`).
- **Total:** **`~31.8 min <= 35 min`** (`100%` resumable via per-job cache + `.done_*` stamps).

### 4.2 Required 3-Patch Update to `argon_audit.py` (Before Running Audit!)
Inspection of `agents/argon-reviewer/tools/argon_audit.py` revealed three exact traps for Batch-1 `WT_LECTIN` fusions that Neon MUST patch cleanly (with unit tests) before auditing:
1. **`_classify_round_row` (`argon_audit.py:639,675-693`):** Currently `POS_CTRL_TOKENS` includes `"wt_lectin"` and `"wt_gal3c"`, which would misclassify ALL Batch-1 `WT_LECTIN-Gal3C x M2` candidates as `is_pos=True` (`n_cand = 0 -> ROUND_FAILED_ZERO_PASS`)! **Fix:** When `profile == "linked_fusion"` and `sequence_track == "wt_lectin_fusion"` (or `module_role == "FUSION_BATCH1"`) and `is_ctl != 1`, classify as a **candidate row**, NOT `is_pos`!
2. **Single-Arm Ablation Controls (`argon_audit.py:795-844`):** Currently `is_neg` flags `ASSAY_INVALID` whenever `neg_ip >= 0.35` — which falsely trips on single-arm controls (`[Gal3C-7A_ctl]–[L*]–[M2_R2]` still binds `Sushi4+Sushi5` via M2!). **Fix:** Support `control_type` column:
   - `double_null_ctl` (`is_ctl=1`): MUST satisfy `dual_iptm < 0.35`, `dual_engagement_ok == 0`, `m1_n624_gly_c45 == 0`, `m2_s4s5_c45 == 0` (else `ASSAY_INVALID`).
   - `arm_ablation_m1`: MUST satisfy `dual_engagement_ok == 0` AND `m1_n624_gly_c45 == 0` (else `ASSAY_INVALID`).
   - `arm_ablation_m2`: MUST satisfy `dual_engagement_ok == 0` AND `m2_s4s5_c45 == 0` (else `ASSAY_INVALID`).
3. **`--check-sequences` `WT_LECTIN-*` Proline Waiver (`argon_audit.py:513-525`):** Add `--allow-wt-lectin-pro` flag that waives ONLY exact `9` native Prolines inside the `Gal3C-C173S` span on explicitly `WT_LECTIN-*`-prefixed fusion rows while STILL strictly enforcing `cys_cnt == 0`, `sequon_cnt == 0`, and `0 Pro` on `M2` + `linker` (audited separately in `m2_ladder.tsv` without any waiver!).

### 4.3 `argon_audit.py --check-round --profile linked_fusion` Hard Pass Criteria & Stop Boundary
```bash
# 1) Audit ALL de novo M2 attenuation rungs (strict 0 Cys / 0 Pro / 0 sequon, zero waivers):
python3 agents/argon-reviewer/tools/argon_audit.py \
  --check-sequences <run>/f0_ladder/m2_attenuation_ladder.tsv --name-col design_id --forbid-sequon

# 2) Audit Batch-1 WT_LECTIN fusions + matched controls (linked_fusion circuit breaker):
python3 agents/argon-reviewer/tools/argon_audit.py \
  --check-round <run>/batch1_fusion_promoted.tsv --profile linked_fusion --min-pass-count 2 \
  --check-sequences <run>/batch1_fusion_promoted.tsv --name-col design_id --forbid-sequon --allow-wt-lectin-pro
```
- **Hard Per-Candidate Pass Gates (ALL mandatory for `batch1_fusion_promoted.tsv`):**
  - **Ternary Dual Engagement (`ctlds4s5_dual_n523_n624`, 3-seed):** `dual_engagement_ok == 1` on `3/3` seeds (`m2_sushi4_c45 >= 10`, `m2_sushi5c_c45 >= 6`, `m1_n624_gly_c45 >= 15`, **`fusion_n523_gly_c45 == 0`**, **`fusion_ctld_c45 == 0`**), `dual_prot_ipTM >= 0.65`, `dual_m1_glyco_ipTM >= 0.60`, `stretch_frac <= 0.85`.
  - **Off-Site & Bare AND-Gate Hygiene:** `ctlds4s5_n523_only`: **`fusion_n523_gly_c45 == 0`**; `s4s5_bare`: **`bare_m1_prot_c45 <= 10`** (no non-specific M1 sticking on bare protein).
  - **Whole-Enzyme & Fold Hygiene:** `full_bare_clash_3A == 0` (Kabsch on `549..726` & `411..726`) AND `full994_clash_3A == 0` (direct `full994_n624_a3g3f` AF3), `apo_intra_domain_contacts <= 10` (`apo_noncollapse_ok == 1`), `apo_m1_pLDDT >= 80.0`, `apo_m2_pLDDT >= 75.0`, `homodimer_ipTM < 0.25`, `his6_dual_ok == 1`.
  - **Sequence Hygiene:** `cys_cnt == 0`, `sequon_cnt == 0`, `m2_pro_cnt == 0`, `linker_pro_cnt == 0`, `linker_len <= 12` (`<= 8` for `M2–L–Gal3C`).
- **Round Promotion & Stop Boundary:** Require **`>= 2` passing Batch-1 fusions across `>= 2` distinct `parent_backbone_id` M2 anchors** + all `3` matched controls calibrated cleanly (`exit 0`, `ACCEPTED`). **HARD STOP after dry-run audit** to assemble the final Batch-1 wet-lab ordering manifest (mapping `Gal3C-7A_ctl -> Gal3C-R186S` + `R0..R3 + R5_ctl` monomers + `L*` fusions + `His6` tags) and verify zero changes to frozen `N624-B02`.
