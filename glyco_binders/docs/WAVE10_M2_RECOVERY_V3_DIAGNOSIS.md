# Wave 10 Track A-v2 Root-Cause Diagnosis & Track A-v3 Engineering Specification (`M2` Anchor Recovery)

**Author:** Platinum (`Pt`, Protein Design Scientific Director) | **Date:** `2026-11-27` | **Campaign:** `N624-G01` (Factor C `P28175`)
**Trigger:** Track A-v2 (`2026-11-27_n624_wave10_m2_v2`, `31.8 min`) cleanly tripped the Mandatory Per-Small-Round Biophysical Circuit Breaker (`audit_m2_v2_summary.json`: `ROUND_FAILED`, exit `2`, `0/2` non-control passers; both `r5_ctl` negative controls validly rejected).
**Parent Spec:** `glyco_binders/docs/WAVE10_M2_RECOVERY_V2_SPEC.md` | **Synced Artifacts:** `glyco_binders/results/wave10_m2_v2/`
**Hard Guardrails:** Stage-1 `N624-B02` (`ready_to_test/N624-B02_2026-11-24/`) FROZEN & untouched; `0 Cys / 0 Pro / 0 N-X-S/T sequon` in all de novo designs; `WT_LECTIN-*` Pro waiver segregated; all server temps under `<DATA_ROOT>/tmp`; dry-run-first (`<= 35 min`) with quantitative `argon_audit.py --check-round` gates.

---

## Executive Decision (1-Line Recommendation)

**DEFAULT PICK (`Option V3-A`): Abandon convex, polar-only `Sushi4` Cavity 1 (`0.5%` hydrophobic SASA) and pivot M2 anchor generation to the concave `Sushi4 + LCCL` interdomain cleft (`Pocket #1`: `1,192 A^2` intact SASA, `21.3%` hydrophobic, `R_void = 15.3 A`, `d_gly12 >= 9.5 A`, `d_CTLD >= 9.7 A`, `d_glycent = 21.5 A`) using a void-centered `R = 28.0 A` `real_seq` RFD4 crop (`382 <= 384` tokens) + contiguous `LCCL+CTLD+Sushi4 (305..611)` AF3 validation, reserving normalized-clash `af3_hall` strictly as a polisher on seeds already passing `ipTM >= 0.45, ctld == 0`.**

---

## 1. Quantitative Root-Cause Diagnosis of Track A-v2 (`2026-11-27_n624_wave10_m2_v2`)

Wall-clock breakdown (`timings.tsv`, `1,907 s = 31.8 min`): `stage_v2b_gen_mpnn` `739 s` | `stage_v2b_triage` `120 s` | `stage_v2a_hall_val` `1,033 s` | `stage_v2_reglyco` `15 s` | `stage_report` `0 s`.

### 1.1 Step A-v2b A/B (`12 real_seq` vs `12 inert_ser` on Cavity 1 + All-12-Sugar `A3G3F`)

Grounded in `v2b/m2_v2b_gates.tsv`, `v2b/m2_v2b_ab_summary.json`, `v2b/m2_v2b_solmpnn.tsv`, and `v2b/m2_v2b_triage.tsv`:

| Metric (`n = 12` per arm) | `real_seq` (seed `3101`) | `inert_ser` (seed `3102`) | Statistical / Biophysical Interpretation |
|---|---:|---:|---|
| Binder length (`aa`, med) | `64–82` (`74.0`) | `63–77` (`70.5`) | Both inside `62–82 aa` target window |
| `globularity_ok` | `11/12` | `11/12` | Rod collapse solved (`22/24` globular) |
| **`glycan_clear_ok` (`gly3 == 0`)** | **`8/12` (`66.7%`)** | **`0/12` (`0.0%`)** | **Fisher exact `p = 0.00135` (`real_seq` decisive win)** |
| `min_dist_n624_nd2` (med / range) | **`11.84 A`** (`3.72–19.03`) | **`6.70 A`** (`3.74–10.16`) | `inert_ser` drifted `-5.14 A` straight onto `N624` |
| `sushi4_bsa` (med / max) | **`685.6` / `1,068.1 A^2`** | `609.7` / `1,045.0 A^2` | `+75.9 A^2` median BSA win, yet **`0/24 >= 1,100 A^2`** |
| `full_bare_ok` (`fb25==0, fb3<=2`) | `1/12` (med `fb3 = 99.5`) | `1/12` (med `fb3 = 19.0`) | **`2/24` total** (`v2b_real_seq_010` `fb3=0`, `v2b_inert_ser_010` `fb3=1`) |
| `directed_term_ok` (`<= 28 A`) | `2/12` (med `29.7 A`) | `4/12` (med `30.0 A`) | Cavity-1 center sits `26–33 A` from glycan centroid |
| All pre-MPNN gates pass | `0/12` | `0/12` | Fallback shortlist -> `3` `real_seq` BBs (`004, 001, 003`) to AF3 triage |
| `arm2_n624_a3g3f` AF3 triage (`0/3`) | `ipTM 0.16–0.27`, `ipSAE 0.000`, `ctld 23–40`, `fb3 724–2,267` | n/a | All 3 triaged seqs failed -> Seed #2 fell back to `a2_m2_65_95_008_sol1` |

**Three Verified 3D Geometric Root Causes (Audited on `colab/inputs/full_bare_model.cif` + `arm2_a3g3f_model.cif`):**

1. **Why `real_seq` Decisively Beat `inert_ser` (`8/12` vs `0/12` `gly_ok`, `p = 0.00135`):**
   Mutating all `88` non-Sushi4 shell residues to backbone-only `SER` (`N,CA,C,O`, sidechains stripped) created an out-of-distribution (OOD), chemically featureless shell wall with reduced steric volume, whereas `Sushi4` + the `12`-sugar `A3G3F` retained native chemical identity and `146` real heavy atoms. RFD4's denoiser consequently repelled the binder away from the stripped `SER` shell and onto the real-atom `N624` glycan side (`min_dist_n624_nd2` median collapsed from `11.84 A` to `6.70 A`, giving `gly3 = 1–36` on `12/12` `inert_ser` designs). **Decision:** Permanently retire `inert_ser` for M2 protein-target RFD4; keep native `real_seq`.
2. **Why `fb_ok` Was Only `2/24` (Invisible Walls `10.6–18.9 A` Directly Facing Cavity 1):**
   `select_sushi345_crop_residues(radius_a=10.0, max_residues=156)` built a `151`-residue crop (`8` runs: `303–307, 322–335, 358–364, 380–390, 436–446, 494–498, 539–616, 668–687`) by centering `10.0 A` on **all 63 residues of `Sushi4`** and pruning non-core runs to fit `156` residues. That wasted residues on the irrelevant CTLD backside (`436–446`, `24.7 A` from Cavity 1) while **omitting `64` `full_bare` residues within `24 A` of Cavity 1**, including immediate collision walls directly facing Cavity 1:
   - **`LCCL/Sushi3 fb 345..357` (UniProt `370..382`, `13 aa`):** **`min_d_s4 = 6.86 A`**, **`min_d_cav1 = 10.56 A`** (dropped by `max_residues` pruning!),
   - **`Sushi5 fb 663..667` (UniProt `688..692`, `5 aa`):** `min_d_s4 = 10.26 A`, **`min_d_cav1 = 12.08 A`**,
   - **`Sushi5 fb 709..716` (UniProt `734..741`, `8 aa`):** **`min_d_s4 = 8.29 A`**, **`min_d_cav1 = 14.36 A`**,
   - **`LCCL fb 376..379` (`14.16 A`)** and **`LCCL fb 336..343` (`15.42 A`)**.
   Because a `62–82 aa` globular binder has a `22–28 A` diameter (`Rg = 10.7–13.2 A`), `22/24` backbones extended past the `10 A` shell straight into these invisible `10.6–16 A` `LCCL` and `Sushi5` walls (`fb3 = 5..215`).
3. **Why `sushi4_bsa` Hit a Hard Physical Ceiling at `1,068.1 A^2` (`0/24 >= 1,100`) and AF3 Gave `ipSAE = 0.000`:**
   Shrake-Rupley SASA audit (92-point Fibonacci sphere, `1.4 A` probe) on intact `full_bare_model.cif + 12-sugar A3G3F` proves **Cavity 1 on convex 63-aa `Sushi4` alone is biophysically interface-starved**:
   - Isolated `Sushi4 (549..611)` total SASA = `4,299.8 A^2`; intact `Sushi4` (inside `994-aa` Factor C + `12-sugar A3G3F`) = `3,133.4 A^2`.
   - Across ALL of `Sushi4`, only `17` residues satisfy `d_gly12 >= 8.0 A` and `d_other >= 5.0 A`, totaling `1,409.5 A^2` split across opposite faces.
   - **Cavity 1 (`558, 559, 592, 607, 608, 609`) intact SASA = ONLY `496.0 A^2` total:**
     - `607 (PRO632)` = **`2.3 A^2`** (buried!), `609 (CYS634)` = **`22.2 A^2`** (buried disulfide!), `559 (ASN584)` = `57.6 A^2`,
     - Only **3** hotspots are truly exposed: `558 (GLU583, 146.9 A^2)`, `592 (GLU617, 90.3 A^2)`, `608 (ARG633, 176.7 A^2)`.
   - **Hydrophobic SASA of Cavity 1 = `2.3 A^2` (`0.5%`!!).** Because total BSA `≈ 2 × SASA_buried_target`, burying `75–90%` of Cavity 1 physically caps `sushi4_bsa` at **`~744–1,070 A^2`** — matching our observed `v2b` ceiling (`max 1,068.1 A^2`, median `685.6 A^2`). Worse, with `0.5%` hydrophobic burial on three charged convex sidechains, AF3 has zero hydrophobic driving force to lock the interface (`arm2_ipTM = 0.16–0.27`, `arm2_ipSAE = 0.000` on `3/3` triaged designs).

---

### 1.2 Step A-v2a Direct `arm2_n624_a3g3f` + Lazy `homodimer` `af3_hall` Forensics

Grounded in `v2a/step25_decision.json`, `v2a/hall/*/steps.jsonl`, `v2a/hall/*/af3_hall_*.log`, `m2_v2_summary.tsv`, and `scripts/hallucination/af3_hall/scoring.py`:

| Trajectory (`25` steps) | Seed Source | Best MCMC (`steps.jsonl` / `step25`) | Orthogonal Validation (`seed=1`, `m2_v2_summary.tsv`) | Failure Mechanism |
|---|---|---|---|---|
| `a1v2_s01_035_sol2` (`66 aa`, `seed=31`) | Track A1 `a1_s01_035_sol2` | Step 17 (`random_seed=1956944386`): `loss=0.1259`, `protein_iptm=0.18`, `ipsae_min=0.0`, `iPAE=21.11 A`, `sushi4_contacts=12` (`c45=41`), `ctld=0`, `ctld_hv_buf=0` | `sushi4_ipTM=0.59` (`ipSAE=0.060`), **`arm2_ipTM=0.17` (`ipSAE=0.000`)**, **`m2_sushi4_c45=25`**, **`fusion_ctld_c45=47`**, **`full_bare_clash_3A=1,852`**, `apo_ca_rmsd=0.95 A`, `homodimer=0.39` | Unnormalized `ctld_clash` (`loss=44..74`) + diffusion-seed lottery trap at `ipTM=0.18` |
| `a2v2_cav1_seed2` (`94 aa`, `seed=32`) | Fallback `a2_m2_65_95_008_sol1` | Step 10 (`random_seed=1754284022`): `loss=0.7321`, `protein_iptm=0.27`, `ipsae_min=0.0`, `sushi4_contacts=13` (`c45=25`), **`arm2_ctld_contacts=248`** (`c45=74`), `ctld_hv_buf=16` | `sushi4_ipTM=0.31` (`ipSAE=0.013`), **`arm2_ipTM=0.36` (`ipSAE=0.000`)**, `m2_sushi4_c45=41`, **`fusion_ctld_c45=54`**, **`full_bare_clash_3A=694`**, `apo_pLDDT=89.18`, **`apo_ca_rmsd=3.6335 A`** (`apo_monomer_ok=0`) | Saturated `arm2_ctld_pen` (`<=0.231`) swamped by `ctld_clash` (`0.59 vs 102.1`) + holo beta-sheet deformation (`S78K,L84F`) |
| `a1v2_s01_035_r5_ctl` / `a2v2_cav1_r5_ctl` | Scrambled `0/0/0` controls | n/a | `sushi4_ipTM = 0.09 / 0.12`, `arm2_ipTM = 0.11 / 0.21` | **Assay controls validly rejected** |

**Exact Root Causes in `af3_hall` (`scoring.py` & `steps.jsonl`):**

1. **Unnormalized `ctld_clash` Loss (`scoring.py:290-294`) Swamped the Entire Objective by `100–1,000x`:**
   `_loss_ctld_clash` returns raw heavy-atom + CA clash counts (`hv_buf + 0.5 * ca_buf`), which ranged from `16` to `3,309` during MCMC! Under `loss_weights` sum `st_w_norm = 8.1` (`scoring.py:885-886`), `ctld_clash` (`w = 0.3`) injected **`+0.59` to `+122.5`** into `arm2_glyco.loss`, whereas `protein_iptm` (`w = 2.2/8.1`) spanned only `[0.0, 0.272]` and `arm2_ctld_pen` (`w = 1.5/8.1`, capped at `1.25`) contributed at most **`+0.231`**!
   - Proof in `a1v2_s01_035_sol2/steps.jsonl`: On **step 3**, `protein_iptm` jumped from `0.18 -> 0.42` (`sushi4_contacts = 15`), yet it was **rejected (`loss = 54.79`, `ctld_hv_buf = 1,949`)**. Meanwhile **step 2** (`protein_iptm` *dropped* `0.20 -> 0.18`, `sushi4_contacts` *dropped* `7 -> 3`) was **accepted (`loss = 2.10 -> 0.90`)** solely because `ctld_hv_buf` fell from `65` to `20`!
2. **Why `a1v2_s01_035_sol2` Stayed at `arm2_ipTM = 0.18` (`ctld=0, clash=0` on `seed=31`) Yet Collapsed to `ctld=47, full_bare=1,852` on `seed=1`:**
   Look at `stage_v2a_hall_val.log`: every MCMC step draws a **different random AF3 diffusion seed** (`step 0: 1026426003`, ..., `step 14: 48924480`, `step 17: 1956944386`, ..., `step 25: 1862453237`). At **`protein_iptm = 0.18, ipSAE = 0.000, iPAE = 21.11 A`**, AF3 has **zero binding confidence** — the binder's docked pose is pure diffusion-noise lottery. On steps 14 and 17, a lucky diffusion seed happened to place the unbound helical bundle on the solvent side (`ctld_hv_buf = 0`, `arm2_ctld_contacts = 0`, `m2_sushi4_c45 = 41`), slashing `loss` from `44–74` to `0.1259`. Because `T = 0.0167`, MCMC was **permanently frozen** in that noise minimum (`8/8` subsequent steps rejected with `loss = 0.46–74.2`, except step 20 `loss = 0.1502`, `p_accept = 0.188`). Re-evaluating the identical sequence on orthogonal `seed=1` simply drew a typical diffusion pose (`ipTM = 0.17, ipSAE = 0.0`), where the weak binder landed back onto CTLD (`fusion_ctld_c45 = 47`, `full_bare_clash_3A = 1,852`).
3. **Why `a2v2_cav1_seed2` Drifted to `ctld = 74` (`arm2_ctld_contacts = 248`) and Lost Holo Fold (`apo_ca_rmsd = 3.63 A`):**
   - `a2_m2_65_95_008_sol1` (`94 aa` beta-sheet from old Track A2 open patch) began at step 0 with `ctld_hv_buf = 2,756` (`loss = 77.46`, `arm2_ctld_contacts = 113`). On step 10 (`S78K, L84F`, `random_seed = 1754284022`), `ctld_hv_buf` dropped to `16` (`loss = 0.7321`), beating every other step by `10–90` loss units **even while `arm2_ctld_contacts` surged to `248`** (`fusion_ctld_c45 = 74` in validator) — because `arm2_ctld_pen` saturates at `50` contacts (`0.231` loss)!
   - In `n624_wave10_recovery_dryrun.py:711`, `apo_ca_rmsd = _compute_apo_ca_rmsd(cp_apo, cp_a2, binder_chain="B")`. `a2v2_cav1_seed2` still folded cleanly as an isolated monomer (`apo_pLDDT = 89.18`), but its step-10 mutations (`S78K, L84F`) destabilized the beta-sheet in the complex (`arm2_binder_pLDDT = 73.68`, `rg_norm` expanded `2.223 -> 2.487`), causing `3.6335 A` holo-vs-apo deformation (vs `0.3922 A` in parent `a2_m2_65_95_008_sol1`) as it unwrapped onto CTLD (`fusion_ctld_c45 = 54`, `full_bare_clash_3A = 694`).

---

### 1.3 Subtle `argon_audit.py` Bug & Exact 3-Line Fix

In `m2_v2_report.json`, `audit_m2_v2_promoted.json` returned **`ACCEPTED` (exit `0`)** even though `m2_v2_promoted.tsv` contained **`0` non-control rows** (only the `2` `r5_ctl` negative-control rows).
- **Exact Code Cause (`agents/argon-reviewer/tools/argon_audit.py:1029-1043`):**
  ```python
  # (e) ROUND_FAILED_ZERO_PASS
  if n_cand > 0 and passing_candidates < int(min_pass_count):
  ```
  Because `n_cand == 0`, the `if n_cand > 0` guard skipped `--min-pass-count 2` entirely!
- **Recommended 3-Line Fix (`argon_audit.py:1030`):**
  ```python
  if int(min_pass_count) > 0 and passing_candidates < int(min_pass_count):
      msg_detail = "0 non-control candidate rows present" if n_cand == 0 else f"{passing_candidates}/{n_cand} non-control candidates passed"
      issues.append(AuditIssue(file=label, line=1, rule="ROUND_FAILED_ZERO_PASS", message=f"profile={profile}: {msg_detail} (required min_pass_count={min_pass_count})"))
      verdict = _elevate_verdict(verdict, "ROUND_FAILED")
  ```
  *(Callers auditing control-only tables explicitly pass `--min-pass-count 0`; any round gate requiring `--min-pass-count >= 1` will now fail cleanly with exit `2` on empty/control-only promoted tables.)*

---

## 2. Factor C 3D Interdomain Epitope & Lessons Audit (`full_bare_model.cif` + `arm2_a3g3f_model.cif`)

### 2.1 Quantitative Comparison of Candidate Anchor Epitopes Around `N624 A3G3F`

3D KD-tree sphere-packing void scan (`R_void = 11.0..15.5 A`, `0` clashes against all `994` Factor C residues and all `146` `A3G3F` heavy atoms, `d_gly12_surf >= 4 A`, `d_CTLD_surf >= 3 A`, `d_glycent_surf <= 28 A`, `d_N523_surf >= 15 A`) + Shrake-Rupley SASA & `pLDDT` audit on `full_bare_model.cif`:

| Candidate Epitope | Domain Footprint (full_bare / UniProt) | Folded Res (`pLDDT`) | Intact Target SASA (`A^2`) | Hydrophobic SASA (`%`) | Est. Max Total BSA (`A^2`) | `R_void` (`A`) | `min_d_gly12` (`A`) | `min_d_CTLD` (`A`) | `min_d_glycent` (`A`) | `min_d_N523` / `N767` (`A`) | RFD4 Void Crop (`<= 384` tok) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Cavity 1 (`v2b` baseline)** | `S4`: `558,559,592,607–609` | `6` (`89.6`) | `496.0` | **`2.3` (`0.5%`)** | `744–1,068` | `15.0` | `12.37` | `17.02` | `19.8` | `22.8` / `77.9` | `151+146+82 = 379` (missed `64` walls) |
| **`Pocket #1_safe` (`Sushi4 + LCCL` cleft — PICK)** | `S4`: `551–558,606,608` + `LCCL`: `330,353,356,359,360,380–384` | **`19` (`85.6`, min `78.5`)** | **`1,192.4`** (`S4=704.5`) | **`254.5` (`21.3%`)** | **`1,789–2,146`** | **`15.3`** | **`7.37`** (`9.47` on 10 hotspots) | **`6.50`** (`9.74` on 10 hotspots) | **`20.6`** (`21.5` on hotspots) | **`23.3`** (`25.8`) / **`77.9`** | **`R=28 A`: `141+146+95 = 382` (0 walls `<28 A`)** |
| **`Pocket #3` (`S4+LCCL` far-gly)** | `S4`: `553–559,606,608` + `LCCL`: `379–385` | `16` (`86.3`, min `78.5`) | `1,144.7` (`S4=637.9`) | `175.9` (`15.4%`) | `1,717–2,060` | `11.3` | `9.47` | `12.32` | `21.5` | `25.8` / `77.9` | `R=24 A`: `110+146+88 = 344` |
| **`Pocket #4` (`Sushi4 + Sushi5` core — Backup #1)** | `S4`: `558,559,608–611` + `S5c`: `613,712,713,715` | `10` (`90.6`, min `83.2`) | `972.2` (`S4=598.8`) | `145.9` (`15.0%`) | `1,458–1,750` | `14.3` | `14.55` | `24.45` | `26.4` (`26–48`) | `29.1` / `68+` | `R=26 A`: `106+146+88 = 340` *(near disordered `S5` loop `630–669`, `pLDDT 38–53`!)* |
| **`Pocket #6` (`S5c + S4`)** | `S4`: `579,592` + `S5c`: `673,676–680,686` | `9` (`85.6`, min `72.0`) | `781.9` (`S4=217.7`) | `53.3` (`6.8%`) | `1,173–1,407` | `13.0` | `11.15` | `12.63` | `19.8` | `18.1` *(tight)* | `R=24 A`: `91+146+80 = 317` |

**Key Structural-Biology Facts Verified Directly on `full_bare_model.cif`:**
1. **`LCCL (305..399)` + `CTLD (411..548)` + `Sushi4 (549..611)` Forms a Rigid, Disulfide-Complete `307-aa` Contiguous Module:**
   - All `14` Cys in `fb 305..611` form **`7` intact internal disulfides** (`306–329`, `325–349`, `411–422`, `439–539`, `513–531`, `551–596`, `582–609`; **`0` unpaired Cys**!).
   - `LCCL (305..399)` packs tightly against `Sushi4 (549..611)` with **`101` heavy-atom contacts `< 4.5 A`** (stronger than `Sushi4–Sushi5` = `93`, `CTLD–Sushi4` = `56`, or `LCCL–CTLD` = `53`).
   - In `305..611` (1-based): `LCCL = 1..95`, `CTLD = 107..244` (`N523 = pos 194`), `Sushi4 = 245..307` (`N624 = pos 295`).
   - **AF3 Token Budget:** Bare triage (`307 + 70..95 = 377..402` tokens) runs in **JAX bucket `384`/`512`** (`~7–11 s/design`!) while natively keeping `CTLD` present in the exact native multi-domain fold! Full `+12-sugar A3G3F` (`307 + 80 + 146 = 533` tokens) and full heterobivalent ternary `[Gal3C 138]–[10]–[M2 80]` (`307 + 228 + 146 = 681` tokens) both fit cleanly inside **JAX bucket `768`**!
2. **Why `Pocket #4` (`Sushi4–Sushi5`) Is Backup #1 Rather Than Primary:**
   `Sushi5` (`fb 612..728`) contains a **40-aa disordered insertion loop (`fb 630..669`, mean `pLDDT = 41.3–59.4`, `fb 640/642 = 37.7/40.4`)** sitting directly inside `19 A` of `Pocket #4` center, plus `Pocket #4` sits farther from the `N624` glycan centroid (`26.4–47.6 A` vs `20.6–26.4 A` for `Pocket #1`) and offers `220 A^2` less intact SASA (`972` vs `1,192 A^2`).

### 2.2 Actionable Lessons from Stage-1 `N624-B02` (Frozen) and Colab M2 (`s01..s05`)

- **Stage-1 `N624-B02` (`ready_to_test/N624-B02_2026-11-24/{metrics,whole_enzyme/summary}.tsv`, untouched):** Every high-confidence winner (`BB25-A`: `113 aa, ipTM=0.85, ipSAE=0.653, 21 enzyme if_res, 0 clash`; `BB02-A`: `99 aa, ipTM=0.79, ipSAE=0.545, 18 if_res, 0 clash`; `BB23-B`: `79 aa, ipTM=0.77, ipSAE=0.518, 19 if_res, 0 clash`; `BB26-A/B`: `74 aa, ipTM=0.75–0.77, ipSAE=0.408–0.530, 20–21 if_res`) used a **`74–113 aa` globular scaffold** burying **`18–21` enzyme interface residues** on the broad amphipathic `N624` face (`TRP627/ALA599/GLY600/ASN624`). Once `12-sugar A3G3F` occupies that face in Stage 2, **`Pocket #1 (Sushi4+LCCL)` is the ONLY non-CTLD, glycan-clear site on Factor C that restores Stage-1-class interface size (`19` folded residues, `1,192 A^2` SASA, `21.3%` hydrophobic) and `70–95 aa` binder volume (`R_void = 15.3 A`)**.
- **Colab M2 (`s01..s05`, `124` retained BBs, `wave10_linked_scout/m2_14strict_candidates.tsv` & `m2_mono_sanity.tsv`):** All `14` strict Colab M2 leads were `49–70 aa` domains built on the obsolete bare `589–592 + 605–608` crop (`605 PRO` is `5.6 A` from root `NAG`; distal `8` sugars absent). `m2_s02_033_mono` (`49 aa`: `arm2_ipTM=0.14, clash=440`), `m2_s01_044_mono` (`52 aa`: `arm2_ipTM=0.09, ctld=26, clash=343`), and `s01_m2_s345_035_sol2` (`66 aa`: failed Track A1 `0.10, ctld=21` and Track A-v2a `0.17, ctld=47, clash=1,852`) confirm **do NOT resume Colab Wave 3 on the old bare crop or attempt further `af3_hall` rescue on `s01_m2_s345_035_sol2`**.

---

## 3. Track A-v3 Engineering Decision Table

| Option | Target Epitope & Generator | Science Pros | Science Cons / Risks | GPU Cost (`work` A100) | Verdict |
|---|---|---|---|---|---|
| **V3-A (DEFAULT PICK)** | **`Pocket #1` Concave `Sushi4 + LCCL` cleft** -> `RFD4-Proteina v0.0.3` (`real_seq`, `R=28 A` void-centered crop + all 12 `A3G3F` sugars, `70–95 aa`, `382 <= 384` tok) -> `SolubleMPNN` (`0/0/0`) -> Contiguous `LCCL+CTLD+Sushi4 (305..611)` AF3 triage (`bare` + `+A3G3F`) -> conditional normalized-clash `af3_hall` polish ONLY if `0.45 <= ipTM < 0.70, ctld == 0` | Restores Stage-1-class concave interface (`1,192 A^2` SASA, `21.3%` hydrophobic, `19` folded res `pLDDT 85.6`); eliminates blind walls (`0` Factor C atoms `< 28 A` omitted); `12-sugar` clearance `>= 9.5 A`; `d_glycent = 21.5 A`; `305..611` has `7` intact disulfides (`0` unpaired Cys) and includes native `CTLD` in every triage pass | Must first verify `305..611` apo AF3 preserves native `LCCL–Sushi4` orientation (`CA RMSD <= 2.0 A`) in Step 0 (`~15 s`); `+A3G3F` validation runs in bucket `768` (`~30 s/eval`) | **`~30–34 min`** (`24` RFD4 BBs + `16` bare AF3 + `4+2` full `+A3G3F`/apo/HD/ReGlyco) | **DEFAULT PICK** |
| **V3-B (Backup #1)** | **`Pocket #4` Concave `Sushi4 + Sushi5` core junction** -> `RFD4` (`R=26 A`, `340 <= 384` tok) -> `SolubleMPNN` -> `CTLD+Sushi4+Sushi5 (411..728)` AF3 | Highest `CTLD` clearance (`24.5 A`) and core `pLDDT` (`90.6`); `14.6 A` from `A3G3F` | Smaller footprint (`972 A^2`, `10` res); adjacent to disordered `Sushi5` loop `630–669` (`pLDDT 37.7–53.4`); marginal linker reach (`d_glycent 26.4–47.6 A`); `411..728` (`318 aa`) is larger than `305..611` (`307 aa`) | `~32–36 min` | **BACKUP #1** (trigger only if V3-A fails Step 0 or Step 3 breaker) |
| **V3-C (Rejected)** | **Cavity 1 (`Sushi4`-only) with wider `R=24 A` `real_seq` shell** | Fixes `fb_ok` (`2/24 -> ~15/24`) and stays on `arm2 (215 aa)` | Physically capped at `496 A^2` target SASA and **`0.5%` hydrophobic SASA** (`max bsa ~1,070 A^2`, `ipSAE = 0.000`); cannot deliver `ipTM >= 0.70, ipSAE >= 0.35` | `~25 min` | **REJECT** |
| **V3-D (Rejected)** | **`Proteina-Complexa`** for M2 generation | High protein-binder hit rates in paper | **Not installed for protein targets:** `work` has only `complexa_ligand.ckpt` (`ligand_only: True`, `docs/tools.md:18`), which cannot condition on protein epitopes | n/a (requires new checkpoint download + harness) | **REJECT** (keep for M1 only) |
| **V3-E (Rejected)** | **Resume Colab M2 Wave 3 (`124` BBs) or direct `af3_hall` from weak `ipTM < 0.30` seeds** | Zero new generation | Old bare `49–70 aa` crop lacks 12 sugars & hits CTLD; `af3_hall` from `ipTM < 0.30` cannot climb out of random-pose diffusion noise in `25` steps | `~20–40 min` wasted | **REJECT** (`af3_hall` strictly polisher-only on `>= 0.45` seeds) |

---

## 4. Surgical Code Prerequisites (`Neon`, `<= 55` Lines Total)

1. **`agents/argon-reviewer/tools/argon_audit.py` (`3` lines, `L1030`):** Enforce `ROUND_FAILED_ZERO_PASS` when `min_pass_count > 0` and `n_cand == 0` (§1.3).
2. **`scripts/colab/prep_m2_sushi345_crop.py` (`~25` lines):** Add `--pocket1-lccl-s4-fullgly` mode implementing void-centered steric selection:
   - Center `POCKET1_VOID_CENTER = (-7.9, -31.9, -5.1)`, `void_radius_a = 28.0`, union with full `Sushi4 (549..611)` and `POCKET1_HOTSPOTS_FULL_BARE = (359, 380, 381, 382, 552, 553, 556, 558, 606, 608)` (UniProt `384, 405, 406, 407, 577, 578, 581, 583, 631, 633`), expand to `min_seg_len = 5` -> exact **`141` protein residues** in `7` runs `[(302,306), (325,346), (349,365), (377,387), (394,410), (548,611), (667,671)]` (`0` omitted `full_bare` atoms `< 28.00 A`).
   - Graft all `12` `A3G3F` sugars (`C..N`, `146` heavy atoms, `12` covalent `_struct_conn` bonds), `inert_shell_aa = None` (`real_seq` ONLY), `seg_min = 70`, `seg_max = 95`, assert `141 + 146 + 95 = 382 <= 384` tokens.
3. **`scripts/hallucination/af3_hall/scoring.py` (`~8` lines, `L290-300`) — Only needed if conditional polish triggers:**
   - Replace unnormalized `_loss_ctld_clash` with bounded normalized clash: `return float(min((hv + 0.5 * ca) / 40.0, 2.5))` (or `math.log1p(hv + 0.5 * ca) / 3.0`), so `ctld_clash` is `O(1)` and cannot swamp `protein_iptm` / `ipsae_min` by `100x`!
   - Raise `_loss_arm2_ctld_pen` cap from `50` to `150` contacts (`0.35` step wall + `0.015 * min(n_ctld, 150)` -> max `2.60`) and support fixed-seed evaluation (`fixed_eval_seed` or `2`-seed mean) during `af3_hall` polishing to eliminate single-seed diffusion lottery.

---

## 5. Exact Track A-v3 Dry-Run Protocol (`<= 35 min` on `work`, `ALLOW_COEXIST_MD=1`)

**Run ID:** `2026-11-27_n624_wave10_m2_v3` | **Script:** `scripts/design/n624_wave10_m2_v3.py`

### Step 0 — Target Fold-Fidelity Sanity Gate (`~15 s`, Mandatory Go/No-Go)
- Slice `LCCL+CTLD+Sushi4` (`fb 305..611`, `307 aa`, `7` intact disulfides, `0` unpaired Cys) sequence and MSA directly from `full_bare_data.json`.
- Run single-seed AF3 apo prediction of `305..611` (`bucket 384`) and compute heavy-CA RMSD of `LCCL (1..95) + Sushi4 (245..307)` (`158` CAs) against `full_bare_model.cif` (`305..399 + 549..611`).
- **Hard Step-0 Circuit Breaker:** Must achieve **`LCCL+Sushi4 CA RMSD <= 2.0 A`** (`LCCL–Sushi4` contact recall `>= 70%`). If `> 2.0 A`, **ABORT V3-A immediately** (zero GPU wasted on RFD4) and switch to Backup #1 (`Pocket #4` `Sushi4–Sushi5`).

### Step 1 — Void-Centered `Pocket #1` Full-12-Sugar RFD4 Generation (`~12 min`)
- **RFD4-Proteina v0.0.3:** `inputs=m2_lccl_sushi4_fullgly_p1_crop_spec.yaml` (`real_seq`, `141` prot + `146` `A3G3F` + `70–95 aa` binder = `382 <= 384` tokens, `10` hotspots `359, 380–382, 552, 553, 556, 558, 606, 608`), `num_replicates=24`, `batch_size=2`, `seed=3201`, `recycle_strategy=thinking_medium`, `compile_lengths=null`, `~metrics` (`~29 s/rep` observed in `v2b` -> `~11.6 min`).
- **Pre-MPNN Biophysical Gates (all evaluated on TRUE `full_bare_model.cif` + TRUE 12-sugar `arm2_a3g3f_model.cif`):**
  - `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`),
  - **`anchor_bsa_total >= 1,250 A^2`** (total BSA against `LCCL 305..399 + Sushi4 549..611`) **AND `sushi4_bsa >= 450 A^2`** (prevents drifting solely onto `LCCL` away from `N624`),
  - `full_bare_clash_25A == 0` AND `full_bare_clash_3A <= 2`,
  - `a3g3f_glycan_clash_3A == 0` (all `12` sugars) AND `min_dist_n624_nd2 >= 8.0 A`,
  - `directed_term_ok == 1` (`d_term_glycent <= 28.0 A`, `term_rasa_complex >= 0.40`).
- **Step-1 Circuit Breaker:** Require `>= 4/24` backbones passing (`fb3 <= 2`, `gly3 == 0`, `anchor_bsa >= 1,100 A^2`, `glob == 1`); if `0/24` pass, **STOP** and report geometry failure before MPNN/AF3.

### Step 2 — Multi-Chain SolubleMPNN (`~1.5 min`)
- Shortlist top `<= 8` distinct passing backbones (ranked by `m2_gates_pass`, `fb3`, `gly3`, `-anchor_bsa_total`, `d_term_glycent`).
- Run multi-chain `SolubleMPNN` (`--bias_AA "C:-100,P:-100,A:-0.5"`, `8` samples/BB) conditioned on the intact `LCCL + Sushi4` interface PDB; retain top `2` unique `0/0/0` (`ala_frac <= 0.25`) sequences per backbone (`<= 16` sequences).

### Step 3 — Fast Contiguous `LCCL+CTLD+Sushi4` Bare AF3 Triage (`~4.5 min`)
- Hot-JAX AF3 (`num_recycles=3`, `num_diffusion_samples=1`, `buckets=[256, 384, 512, 768]`, `seed=1`) on contiguous `LCCL+CTLD+Sushi4 (305..611)` bare (`377–402` tokens -> bucket `384/512`, `~11 s/seq`) for all `<= 16` sequences (`~3 min` + compile).
- **Triage Promotion Gate:** `bare_ipTM >= 0.55`, `bare_ipSAE >= 0.25`, `m2_sushi4_c45 >= 10`, `m2_lccl_c45 >= 8`, `fusion_ctld_c45 == 0`, `full_bare_clash_3A <= 5`, `binder_pLDDT >= 75.0`.
- **Step-3 Circuit Breaker:** If `0/16` reach `bare_ipTM >= 0.45` with `fusion_ctld_c45 == 0` and `m2_sushi4_c45 >= 10`, **STOP** (`ROUND_FAILED`) and pivot to Backup #1 (`Pocket #4` `Sushi4–Sushi5`) without wasting `+A3G3F` or `af3_hall` compute.

### Step 4 — Orthogonal `+A3G3F` Validation, Controls & CPU `ReGlyco` (`~11 min` + `~20 s` CPU)
- Select top `<= 4` distinct passing parent backbones (`1` sequence/BB) + **`2` matched interface-scrambled negative controls** (`*_r5_ctl`, `is_ctl=1`, `0/0/0`).
- Run orthogonal AF3 on each:
  1. **`LCCL+CTLD+Sushi4 + A3G3F (12 sugars)`** (`523–548` tokens, bucket `768`, `1` seed on all `4+2` + `2` extra seeds [`seed=2,3`] on any candidate passing `seed=1` with `glyco_ipTM >= 0.65, ctld == 0, fb3 == 0`),
  2. **`apo` monomer** (`seed=1`, bucket `256`: `apo_pLDDT >= 75.0`, `apo_ca_rmsd <= 2.0 A` vs `glyco` bound pose),
  3. **`homodimer`** (`seed=1`, bucket `256`: `homodimer_ipTM < 0.25`),
  4. **Whole-enzyme `full_bare_model.cif` clash (`== 0`)**, `anchor_bsa_total`, `sushi4_bsa`, globularity, `d_term_glycent`, and **offline CPU `ReGlyco`** (`A:624` & `A:523`, `100` frames).
- **Conditional Polisher Branch (`<= 5 min`, OFF by default):** Triggered ONLY if `0` candidates hit `glyco_ipTM >= 0.70` directly AND `>= 1` distinct backbone passes `0.45 <= glyco_ipTM < 0.70`, `fusion_ctld_c45 == 0`, `full_bare_clash_3A <= 2`, `apo_monomer_ok == 1`. Run `15` steps of bare `LCCL+CTLD+Sushi4` (bucket `384/512`, `~11 s/step`) + lazy `homodimer` with **fixed-seed evaluation + normalized `ctld_clash`** (§4.3), followed by orthogonal 3-seed `+A3G3F` validation.

---

## 6. `argon_audit.py --check-round` Pass Criteria & Stop Boundary

Command (run on BOTH `m2_v3_summary.tsv` AND `m2_v3_promoted.tsv` after applying §1.3 fix):
```bash
python3 agents/argon-reviewer/tools/argon_audit.py \
  --check-round <m2_v3_promoted.tsv> --profile m2_anchor --min-pass-count 2 \
  --check-sequences <m2_v3_promoted.tsv> --name-col design_id --forbid-sequon
```

- **Hard Per-Candidate Promotion Gates (ALL mandatory):**
  - `lccl_s4_bare_ipTM >= 0.70`, `lccl_s4_a3g3f_3seed_mean_ipTM >= 0.70` (min seed `>= 0.65`), `ipSAE >= 0.35`,
  - `m2_sushi4_c45 >= 10` AND `m2_lccl_c45 >= 8` (total `m2_anchor_c45 >= 20`), **`fusion_ctld_c45 == 0`** (3-seed max `== 0`),
  - **`full_bare_clash_3A == 0`** (3-seed max `== 0`), `anchor_bsa_total >= 1,250 A^2` (`sushi4_bsa >= 450 A^2`),
  - `binder_pLDDT >= 80.0`, `apo_pLDDT >= 75.0`, `apo_ca_rmsd <= 2.0 A` (`apo_monomer_ok == 1`), `homodimer_ipTM < 0.25`,
  - `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`),
  - `reglyco_n624_accept >= 0.80`, `reglyco_n523_accept >= 0.90`, `d_term_glycent <= 28.0 A`, `cys_cnt == pro_cnt == sequon_cnt == 0`.
- **Mandatory Control Sanity (`ASSAY_INVALID` exit `3` if violated):** Both `*_r5_ctl` negative controls MUST fail (`bare_ipTM < 0.35`, `glyco_ipTM < 0.35`).
- **Round-Level Promotion Gate & Stop Boundary:**
  - `>= 2` passing candidates across **`>= 2` distinct `parent_backbone_id`s** + both `r5_ctl` controls MUST exit **`0` (`ACCEPTED`)** on BOTH `--check-round` and `--check-sequences --forbid-sequon`.
  - **Hard Stop Boundary:** Stop after this `<= 35 min` dry run, sync all compact summaries + PyMOL bundles, and run `Argon` audit before any batch scaling, attenuation ladder, or `[WT_Gal3C-C173S]–[linker]–[M2]` ternary fusion run.
