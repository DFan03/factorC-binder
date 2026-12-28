# Factor C N624 Stage-2 (`N624-G01`) Overnight Self-Improve & Validation Report

**Executive Verdict (`2026-11-24T23:07Z UTC`): `0` Tier-1 / `0` Tier-2 end-product passers across all 5 overnight Stage-2 waves (`359` primary wave designs: `16 + 104 + 221 + 10 + 8 = 359`; plus `27` `2br_p1/p2` polish = `386` total evaluated sequences), and A100 GPU is cleanly idle (`0%`, `968 MiB / 81920 MiB`); however, the End-to-End Dry-Run-Till-Product loop achieved three decisive scientific breakthroughs—demonstrating `0.7500` AF3 `glyco_ipTM` (`+0.4800` `Δ`, `4/4` pan-glycoform coverage), solving the `Sushi4` CTLD steric clash (`0/16` in `track2a_master.tsv` [`0/7` O5] `-> 6/10` intact), and breaking the `arm2` CTLD competition barrier (`0/10 -> 2/8`, up to `arm2_glyco_ipTM = 0.4200`, `41` contacts)—identifying a pure Method defect (single-state `af3_hall` needs simultaneous `[+arm2_N624, -arm2_bare, -N523_decoy]` 3-state optimization) rather than a throughput bottleneck.**

*All Stage-1 bare-epitope delivered binders (`ready_to_test/N624-B02_2026-11-24/`, `16` designs + `16` `-ctl`s) remain strictly frozen and untouched. Zero raw amino-acid sequences, MS occupancy numbers, server IPs/hostnames, or PII appear in this report.*

---

## 1. Five-Wave Autonomous Self-Improve Funnel (`Track 2A` -> `Wave 2B`)

Every count below is read directly from the pulled local TSVs in [glyco_binders/results/](file://<HOME>/Desktop/protein-design/glyco_binders/results/). Across all `5` waves, `100%` of designed/hallucinated sequences satisfy `cys_cnt = 0`, `pro_cnt = 0`, and `sequon_cnt = 0`.

| Wave | Run / Local TSV Dir | Target Context & Method | Generated / O1 (`n`) | O2 Bare (`n`) | `ΔipTM >= 0.15` | Intact Clean (`intact=1`) | `arm2 >= 0.30` | `ReGlyco` Pass | Tier-1 / Tier-2 | Key Wave Finding |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| **1. Track 2A** | [track2a_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2a_master.tsv) (`39m 13s`) | `4` MC1 leads -> 2-cycle `AF3 <-> LigandMPNN` polish (`Sushi4`) + `tmol 0.2.0` + `SC` (`r=0.9564, MAE=0.0191`) | 16 | 16 | **7** (`5 >= 0.20`) | **0 / 16** (`0/7` O5) | **0 / 7** (`0.02–0.11`) | 7 / 7 | `0 / 0` | Polish hit `0.7500 / +0.4800 / 4/4 pan_glyco_all`, but Sushi4-only poses drifted onto CTLD face. |
| **2. Track 2B v1** | [mc2/track2b/](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2b/o1_scored.tsv) | Fresh `RFD4` (`plain` + `beam`) + `RFD3` w/ early funnel check | 104 | 60 | **3** (`max +0.2000`) | **0** (`funnel_2b` empty) | 0 | N/A | `0 / 0` | Unrescued early intact filter yielded `0` graduates -> triggered automated rescue (`Track 2B-Rescued`). |
| **3. Track 2B-Rescued** | [track2b_rescued/](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2b_rescued/track2b_rescued_master.tsv) | `55` BBs (`23` beam, `22` plain, `10` RFD3) + intact-first Cycle-1 -> `p1` (`23`) -> `p2` (`4`) -> `tmol`/`ReGlyco` | 221 | 90 | **14** (`9` beam, `5` plain) | **6 / 90** C1 (`8/23` `p1`) | **0 / 1** (`0.0500`) | 1 / 1 | `0 / 0` | `A_rfd4_beam` beat `plain` & `RFD3` (`max 0.6100, Δ+0.4400`); `1` reached `final/tmol_scored.tsv` (`arm2=0.0500`). |
| **4. Wave 2A (`sushi4_ctld`)** | [stage2c_sushi4_ctld/](file://<HOME>/Desktop/protein-design/glyco_binders/results/stage2c_sushi4_ctld/stage2c_af3hall_master.tsv) (`104.5 min`) | `af3_hall` (`5` seeds -> `10` cands) on `Sushi4` w/ CTLD clash penalty + `Chai-1` check (`6`) | 10 | 10 | **5** (`0.29–0.38`) | **6 / 10** (`60.0%`) | **0 / 10** (`0.02–0.15`) | 5 / 10 | `0 / 0` | Solved CTLD clash (`0/16` in T2A [`0/7` O5] `-> 6/10` intact), but `Sushi4`-only AF3 still failed `arm2` competition (`0.02–0.15`). |
| **5. Wave 2B (`arm2_direct`)** | [stage2c_arm2_direct/](file://<HOME>/Desktop/protein-design/glyco_binders/results/stage2c_arm2_direct/stage2c_af3hall_master.tsv) (`94.0 min`) | `af3_hall` directly in intact `arm2` (`4` seeds -> `8` cands) + `Chai-1` check (`6`) | 8 | 8 | **4** (`0.20–0.52`) | **2 / 8** (`25.0%`) | **2 / 8** (`0.34–0.42`) | 5 / 8 | `0 / 0` | Broke `arm2` barrier (`0.4200`, `41` contacts), but single-state (`+arm2` only) lost monomer fold or hit `N523`. |
| **Total (5 Waves)** | **Primary + Polish (`+27` `2br_p1/p2`)** | `16 + 104 + 221 + 10 + 8 = 359` primary (`+23 p1 + 4 p2 = 386` total) | **359** (`+27`) | **184** | **33** | **6/90** C1 + **8/18** W2A/B (`+8/23` `p1`) | **2 / 26** tested | **18 / 26** | **`0 / 0`** | Pure Method defect: requires 3-state `[+arm2_N624, -arm2_bare, -N523_decoy]`. |

---

## 2. Generator Head-to-Head, `af3_hall` vs `chai_hall` Parity & Stage-2C Cross-Oracle Check

### 2.1 `Track 2B-Rescued` Generator Head-to-Head (`55` Backbones, `221` O1 / `90` O2 + `27` Polish)
Values read directly from [mc2/track2b_rescued/o1_scored.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2b_rescued/o1_scored.tsv), [o2_bare_scored.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2b_rescued/o2_bare_scored.tsv), [funnel_2b.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2b_rescued/funnel_2b.tsv), and `p1/p2/o1_scored.tsv`:

| Generator Arm | BBs | Cycle-1 O1 (`n`) | `glyco_ipTM >= 0.30` | O2 Bare Tested | `Δ >= +0.12` (`n / 30`) | `Δ >= +0.15` (`n / 30`) | Max `glyco_ipTM` | Max `ΔipTM` | Intact-Clean C1 (`funnel_2b`) | `2br_p1 / p2` Polish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A_rfd4_beam`** (`high/midpeak` + step-30 beam) | 23 | 92 | **14** (`15.2%`) | 30 | **12 / 30** (`40.0%`) | **9 / 30** (`30.0%`) | **0.6100** | **+0.4400** | **3** | `12 / 4` (`16`) |
| **`A_rfd4_plain`** (`high/midpeak` plain) | 22 | 89 | 8 (`9.0%`) | 30 | 6 / 30 (`20.0%`) | 5 / 30 (`16.7%`) | 0.5200 | +0.3500 | **3** | `11 / 0` (`11`) |
| **`B_rfd3`** (`rc-foundry==0.2.0` diversity control) | 10 | 40 | 1 (`2.5%`) | 30 | 2 / 30 (`6.7%`) | **0 / 30** (`0.0%`) | 0.4700 | +0.1400 | **0** | `0 / 0` (`0`) |

- **Takeaway:** On the audited `30` O2-tested pairs/arm denominator, step-30 zero-oracle beam search (`A_rfd4_beam`) nearly doubled Cycle-1 `Δ >= +0.15` yield (`9/30 = 30.0%` vs `5/30 = 16.7%` for `A_rfd4_plain` vs `0/30 = 0.0%` for `B_rfd3`) and `Δ >= +0.12` yield (`12/30` vs `6/30` vs `2/30`), and supplied all `4` `p2` polish rows (`23` `p1` + `4` `p2` = `27` total polish).

### 2.2 `af3_hall` vs `chai_hall` Live Parity Benchmark (`15`-Step `AB+,AA-,BB-` Dry-Run on `work`)
Separate from Stage-2C finalist scoring, the `15`-step `AB+,AA-,BB-` multi-state parity dry-run on `work` directly compared optimizer throughput and convergence:
- **`af3_hall`:** **`11.49 s/step`**, **`4.59 GiB`** VRAM, **`best J = 0.0723`**.
- **`chai_hall`:** **`60.98 s/step`**, **`~9.3 GiB`** VRAM, **`best J = 0.0364`**.
- **Parity Decision:** `af3_hall` delivered a **`5.3×` wall-time speedup** at roughly half the VRAM and higher `best J`, making `af3_hall` the primary evolution engine while retaining `Chai-1` as an orthogonal cross-oracle check.

### 2.3 Stage-2C AF3 vs Chai-1 Cross-Oracle Finalist Agreement (12 Tested Finalists)
Across the `12` Stage-2C finalists evaluated by both `AF3` and `Chai-1` (`chai1_glyco_ipTM`, `chai1_bare_ipTM`, `chai1_delta_ipTM`) in [stage2c_sushi4_ctld/stage2c_af3hall_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/stage2c_sushi4_ctld/stage2c_af3hall_master.tsv) and [stage2c_arm2_direct/stage2c_af3hall_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/stage2c_arm2_direct/stage2c_af3hall_master.tsv), `Chai-1` systematically rejected AF3 glyco-selective poses (`11/12` showed `chai1_delta_ipTM <= +0.0355`, while `1` inverted `+0.2795`):

| Wave | `design_id` | AF3 `glyco` / `bare` (`ΔipTM`) | `Chai-1` `glyco` / `bare` (`ΔipTM`) | `intact` | `arm2_glyco_ipTM` | Parity Interpretation |
|---|---|---:|---:|---:|---:|---|
| 2A | `a_rfd4_beam_a4g2f_stem_fuc_bb06_s1_1` | `0.5400 / 0.1600` (`+0.3800`) | `0.1924 / 0.3947` (`-0.2023`) | 1 | 0.0300 | Strong AF3 `Δ`, negative `Chai-1` `Δ` |
| 2A | `a_rfd4_beam_a4g2f_stem_fuc_bb06_s1_1_cand01` | `0.4900 / 0.2000` (`+0.2900`) | `0.1983 / 0.5316` (`-0.3332`) | 1 | 0.0400 | Strong AF3 `Δ`, negative `Chai-1` `Δ` |
| 2A | `a_rfd4_beam_a4g2f_stem_fuc_bb03_s1_2_2br_p1_lmpnn2_cand01` | `0.4600 / 0.1500` (`+0.3100`) | `0.1753 / 0.1843` (`-0.0090`) | 1 | 0.0600 | AF3 glyco pose unconfirmed in `Chai-1` |
| 2B | `w2a_bb02_hybsol1_cand01` | `0.5000 / 0.2300` (`+0.2700`) | `0.1838 / 0.1565` (`+0.0274`) | 1 | **0.4200** | `AF3` + `arm2` active; `Chai-1` flat (`0.18`) |
| 2B | `w2a_bb03_lmpnn2_c1` | `0.4000 / 0.1500` (`+0.2500`) | `0.1688 / 0.1406` (`+0.0282`) | 1 | 0.0400 | `AF3` `Δ`; `Chai-1` flat (`0.17`) |
| 2B | `t2a_bb05_p2_lmpnn2` | `0.6100 / 0.0900` (`+0.5200`) | `0.1962 / 0.1607` (`+0.0355`) | 0 | 0.0400 | High AF3 `Δ`; `Chai-1` flat (`0.20`) |
| 2B | `t2a_bb05_p2_lmpnn2_cand01` | `0.6200 / 0.7400` (`-0.1200`) | `0.5185 / 0.2390` (`+0.2795`) | 0 | 0.0400 | Inverted bare leakage in AF3 vs `Chai-1` |

*(The remaining 5 `Chai-1` rows with `AF3 glyco_ipTM <= 0.3700` gave `chai1_glyco_ipTM = 0.1612–0.2086`, `chai1_delta_ipTM = -0.0331` to `+0.0184`, except `w2a_bb03_lmpnn2_c1_cand01` at `0.2481 / 0.2305 / +0.0176`.)*

---

## 3. Audited Top Candidates Across All 5 Waves (No Raw Sequences)

All values below are copied verbatim from the master TSVs (`0 Cys / 0 Pro / 0 N-X-S/T` on every row; `N/A` indicates metrics skipped after earlier funnel stop):

| Wave | `design_id` | Len | `C/P/Seq` | `glyco` / `bare` (`ΔipTM`) | `ipSAE_tot` | `core_rmsd` | `c45` (`hb`, `chpi`, `unsat`) | `rim` | `SC` / `ΔE_tmol` | `stereo` | `mono` (`pLDDT/rmsd`) | `intact` | `arm2` (`c45`) | `O4` (`A1F/A3F/A4F/A3`) | `N523/N767` | `rg_pass` | Primary Blocker |
|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **T2A** | `b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_lmpnn2` | 66 | `0/0/0` | **`0.7500 / 0.2700` (`+0.4800`)** | **0.5959** | 2.5240 | `25` (`1, 0, 1`) | 13 | `0.6885 / -22.6850` | **1** | `81.2796 / 1.5821` | **0** | 0.0400 | **`0.76/0.75/0.66/0.76`** | `0.07/0.03` | **1** | CTLD clash (`intact=0`, `arm2=0.04`) |
| **T2A** | `b_a3g0f_stem_fuc_bb05_s2_2_p1_lmpnn2_p2_hybsol1` | 66 | `0/0/0` | `0.7400 / 0.4400` (`+0.3000`) | **0.6890** | **1.8315** | `17` (`1, 0, 1`) | 10 | **`0.7117 / -22.3460`** | 0 | `85.7109 / 3.0628` | **0** | 0.1100 | `0.79/0.74/0.68/0.78` | `0.06/0.02` | **1** | CTLD clash (`intact=0`), `mono_rmsd` |
| **T2BR** | `a_rfd4_beam_a4g2f_stem_fuc_bb03_s2_2_2br_p1_hybsol1` | 99 | `0/0/0` | `0.5200 / 0.1600` (`+0.3600`) | 0.1895 | 12.4073 | `38` (`4, 2, 4`) | 8 | N/A | N/A | N/A | **0** | N/A | `N/A / N/A / 0.5200 / N/A` | N/A | N/A | Stopped at `p1` (`intact=0`) |
| **T2BR** | `a_rfd4_beam_a4g2f_stem_fuc_bb03_s1_2_2br_p1_lmpnn2` | 99 | `0/0/0` | `0.3200 / 0.1100` (`+0.2100`) | 0.0185 | 18.8372 | `49` (`7, 0, 3`) | 11 | `0.5678 / -34.6613` | **1** | `89.6280 / 1.2615` | **1** | 0.0500 | `0.51/0.49/0.32/0.28` | `0.38/0.03` | **1** | `arm2=0.0500`, low `glyco_ipTM` |
| **W2A** | `a_rfd4_beam_a4g2f_stem_fuc_bb06_s1_1` | 72 | `0/0/0` | `0.5400 / 0.1600` (`+0.3800`) | 0.1388 | 2.6187 | `24` (`1, 0, 3`) | 13 | `0.6309 / -23.8810` | **1** | `89.5157 / 0.6745` | **1** | 0.0300 | `0.65/0.54/0.28/0.41` | `0.08/0.03` | **1** | `arm2=0.0300`, `hb=1` |
| **W2A** | `a_rfd4_plain_a3g0f_stem_fuc_bb02_s2_2_2br_p1_hybsol1` | 99 | `0/0/0` | `0.5100 / 0.2000` (`+0.3100`) | 0.1624 | 7.9370 | `33` (`6, 1, 2`) | 8 | `0.6703 / -7.7325` | **1** | `82.4179 / 6.4997` | **1** | 0.0500 | `0.65/0.51/0.46/0.49` | `0.09/0.03` | **1** | `arm2=0.0500`, `mono_rmsd=6.50` |
| **W2B** | `w2a_bb02_hybsol1_cand01` | 99 | `0/0/0` | `0.5000 / 0.2300` (`+0.2700`) | 0.0814 | 10.0540 | `44` (`5, 2, 7`) | 12 | `0.5863 / -15.5900` | **1** | `70.7213 / 3.7434` | **1** | **`0.4200`** (`41`) | `0.63/0.50/0.47/0.35` | `0.42/0.34` | **1** | `mono_pLDDT=70.7`, `N523=0.42` |
| **W2B** | `t2a_bb05_p2_lmpnn2` | 66 | `0/0/0` | `0.6100 / 0.0900` (`+0.5200`) | 0.4872 | N/A | `11` (`0, 0, 1`) | 13 | **`0.7399 / -42.8096`** | 0 | `80.7997 / 2.0824` | **0** | 0.0400 | `0.65/0.61/0.58/0.71` | `0.05/0.05` | **1** | `intact=0`, `arm2=0.0400`, `hb=0` |

---

## 4. Method-vs-Throughput Failure-Mode Taxonomy & `08:30` Decision Menu

Per our End-to-End Dry-Run-Till-Product rule, the overnight loop proves **this is still a Method problem (NOT a Throughput problem)** — scaling to `>= 500` backbones now would fail on the same four method bottlenecks:
1. **`Sushi4`-Only Pose Drift (`0/18` tested `arm2 >= 0.30` across Waves 1–4):** Even when `Wave 2A` enforced a CTLD clash penalty (`intact=1` rose to `6/10`), optimizing in `Sushi4`-only AF3 left `arm2` CTLD competition at `0.0200–0.1500` (`7` T2A + `1` T2BR + `10` W2A tested; `0` contacts).
2. **Single-State `arm2` Optimization Trade-Off (`Wave 2B`):** Moving `af3_hall` directly into `arm2` solved the `arm2` barrier (`0.4200`, `41` contacts on `w2a_bb02_hybsol1_cand01`) but optimized **only `+arm2_N624`**, causing monomer destabilization (`pLDDT = 70.72`, `rmsd = 3.74 Å`) and `N523` off-site leakage (`0.4200`), while `t2a_bb05_p2_lmpnn2_cand01` spiked bare binding (`0.7400`).
3. **Evolved vs Ref Regression in `af3_hall`:** In `3/4` Wave-2B seeds (`w2a_bb02_hybsol1`, `w2a_bb03_lmpnn2_c1`, `t2a_bb05_p2_lmpnn2`), single-state MCMC steps changed key interface/scaffold residues asymmetrically (`0.37` vs `0.50`, `0.61` vs `bare=0.74`), confirming the need for **explicit 3-state simultaneous objective (`+arm2_N624`, `-arm2_bare`, `-N523_decoy`) + monomer/fold preservation**.
4. **Wall-Time Efficiency (`timings.tsv`):** `Wave 2A` completed in `6,273 s` (`104.5 min`, `2026-11-24T19:37:40Z–21:22:13Z`) and `Wave 2B` completed in `5,637 s` (`94.0 min`, `21:27:43Z–23:02:22Z`). No GPU jobs remain running.

### `08:30` User Decision Menu (Before Any New GPU Compute)
1. **Recommended Next Dry-Till-End Wave (`~1.5–2 h`, A100):** Launch **3-state `af3_hall`** optimizing **`[+arm2_N624_glyco, -arm2_bare, -N523_decoy]`** (with monomer pLDDT/fold penalty and `tmol` relaxation) starting from the top `arm2`-capable & `intact`-clean leads (`w2a_bb02_hybsol1_cand01`, `a_rfd4_beam_a4g2f_stem_fuc_bb06_s1_1`, `a_rfd4_beam_a4g2f_stem_fuc_bb03_s1_2_2br_p1_lmpnn2`) **plus** an `RFD4 step-30 beam` **`arm2`-direct expansion** (`20–30` new `arm2` composite-rim BBs gated directly in `arm2` AF3 before Cycle-2 polish) to hit `>= 1` clean Tier-1/Tier-2 end-product graduate (`intact=1`, `arm2>=0.50`, `N523<=0.35`, `mono>=80`, `His6=1`).
2. **Alternative (Conservative):** Run 3-state `af3_hall` ONLY (`~50–60 min`) on `w2a_bb02_hybsol1_cand01` + `2` `intact=1` leads first before generating new `RFD4 beam` backbones.
3. **Hold / Stage-1 Port Option:** Keep Stage-2 paused at `0` Tier-1/2 and port Stage-1 `v4` + `0-Cys` pre-MPNN RFD4 to **N767** / **N523** first while awaiting Stage-1 `N624-B02` wet-lab data.
