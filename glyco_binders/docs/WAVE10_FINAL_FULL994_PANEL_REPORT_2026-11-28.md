# Wave 10 `Final Full994 Panel` Report (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_final_full994_panel`
**Argon Audits (all `ACCEPTED`, exit `0`, `0` issues):** [audit_f0_052.json](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/logs/audit_f0_052.json) | [audit_final_full994_panel_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/logs/audit_final_full994_panel_summary.json) | [audit_final_full994_panel_his6.json](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/logs/audit_final_full994_panel_his6.json) | [audit_final_full994_panel_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/logs/audit_final_full994_panel_round.json)

---

**`wave10_final_full994_panel` (`5,624 s` / `93.7 min`, `2026-11-28T10:38:05Z`–`12:11:49Z` UTC) passed Stage A (`f0_052` attenuation ladder, `f0_052_breaker_pass = true`) and delivered `4/10` intact `994-aa` `full994_pass = 1` heterobivalent leads across both all-beta M2 backbones, led by `3/3`-seed-confirmed `099_R2_DEg4v1_WT` (`37/52/0/43/0`, `ov = 0.4600` vs `bare = 0.1500`, `Δ = +0.3100`; 3-seed `0.4500 (min 0.4400)` vs `0.1567`, `Δ_mean = +0.2933`), `2/3`-seed `099_R2_DEg3v6_WT` (`38/52/0/46/0`, `Δ = +0.2400`), and attenuated BB #2 `052_R2_DSASSS_c03` (`50/23/0/33/0`, `bare` dropped `0.3800 -> 0.3500`, `Δ = +0.1300`), with `4/4` controls cleanly ablated and `4/4` Argon Gate B audits `ACCEPTED`.**

---

## 1. Runtime Breakdown (`UTC`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/timings.tsv), [final_full994_panel_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/final_full994_panel_report.json).

- **Total wall time:** `5,624 s` (`93.7 min`), `2026-11-28T10:38:05Z` to `2026-11-28T12:11:49Z`:
  - `dry_check`: `1 s` (`10:38:05Z`–`10:38:06Z`)
  - `stage_f0_052_prep`: `2 s` (`10:38:06Z`–`10:38:08Z`)
  - `stage_f0_052_scores` (`ThermoMPNN-D` + `StaB-ddG` + `tmol`): `205 s` (`10:38:08Z`–`10:41:33Z`)
  - `stage_f0_052_select_and_af3`: `94 s` (`10:41:33Z`–`10:43:07Z`)
  - `stage_full994_gpu` (Stage B Tier 1 + Tier 2a 3-seed + Tier 2b `full994_dual` + `His6`): `5,321 s` (`10:43:07Z`–`12:11:48Z`)
  - `stage_report`: `1 s` (`12:11:48Z`–`12:11:49Z`)

---

## 2. Stage A: `f0_052` Attenuation Ladder (`v3b_s4s5_052_sa_s10_1_K64A_S35G`)

Source files: [m2_052_attenuation_ladder.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/f0_052/m2_052_attenuation_ladder.tsv), [f0_052_breaker.json](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/f0_052/f0_052_breaker.json).

- **Gate & Calibration:** `f0_052_breaker_pass = true` (`5/5` rungs strict `0 Cys / 0 Pro / 0 sequon`; `sign_calibration_ok = true`: `CAL_CORE_HOTSPOT = 0.2944` > `CAL_DISTAL_SURF = 0.0543`, `n_fold_pass = 11`, `stab_tmol_spearman = -0.2091`).
- **`R0_WT` (`WT`):** `bare_pose_ipTM = 0.8600`, `pose_ca_rmsd = 0.0000 A`, `s4/s5c = 62/22` (`84`), `pose_gate_ok = 1`.
- **`R1_mild` (`S39N`):** `bare_pose_ipTM = 0.8600`, `pose_ca_rmsd = 0.4037 A`, `s4/s5c = 58/22` (`80`), `stabddg = 0.4349`, `tmol = -0.0009`, `pose_gate_ok = 1`.
- **`R2_mid` (`S1A,S39N`):** `bare_pose_ipTM = 0.8600`, `pose_ca_rmsd = 0.5021 A`, `s4/s5c = 58/22` (`80`), `stabddg = 0.5498`, `thermompnn = 0.5494`, `tmol = +0.6572` (`stab_tmol_concordant = 1`), `pose_gate_ok = 1`.
- **`R3_weak` (`S1Q,S39N`):** `bare_pose_ipTM = 0.7200`, `pose_ca_rmsd = 3.4616 A`, `s4/s5c = 54/15` (`69`), `stabddg = 0.7822`, `tmol = -0.2380`, `pose_gate_ok = 0`.
- **`R5_ctl` (`12` muts):** `bare_pose_ipTM = 0.1800`, `pose_ca_rmsd = 37.8029 A`, `s4/s5c = 0/0` (`lccl = 55`), `pose_gate_ok = 1`.

---

## 3. Stage B: Intact `994-aa` Panel (`full994_n624` vs `full994_bare` & 3-Seed Confirmation)

Source files: [final_full994_panel_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/final_full994_panel_summary.tsv), [final_full994_panel_promoted.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/final_full994_panel_promoted.tsv).

| `short_tag` (`ctl`) | `apo_c` (`hd`) | `s1` `s4/s5c/ctld/n624/cl22` | `s1` `prot/gly/ov` (`bare`, `Δ`) | `3-seed` `ov mean (min)` vs `bare` (`Δ_mean`, `pass`) | `dual` (`s4/s5c/ctld/n624/n523`, `cl22`, `sel`) | `pass` |
| --- | --- | --- | --- | --- | --- | --- |
| **`099_R2_DEg4v1_WT`** (`0`) | `7` (`0.0800`) | **`37/52/0/43/0`** | `0.44/0.48/`**`0.4600`** (`0.1500`, **`+0.3100`**) | **`0.4500 (0.4400)` vs `0.1567` (`+0.2933`, `3/3`)** | `0/0/71/0/32`, `2`, `0` | **`1`** |
| **`099_R2_DEg3v6_WT`** (`0`) | `0` (`0.0800`) | **`38/52/0/46/0`** | `0.33/0.49/`**`0.3900`** (`0.1500`, **`+0.2400`**) | **`0.4167 (0.3900)` vs `0.2433` (`+0.1733`, `2/3`)** | `0/0/8/0/63`, `2`, `0` | **`1`** |
| **`052_R2_DSASSS_c03`** (`0`) | `0` (`0.0900`) | **`50/23/0/33/0`** | `0.43/0.43/`**`0.4800`** (**`0.3500`**, **`+0.1300`**) | `0.4033 (0.3500)` vs `0.3233` (`+0.0800`, `1/3`) | `53/10/0/0/35`, `0`, `0` | **`1`** |
| **`052_R0_DSASSS_c03`** (`0`) | `0` (`0.1100`) | **`50/23/0/50/0`** | `0.42/0.42/`**`0.4800`** (`0.3800`, **`+0.1000`**) | `0.4167 (0.3800)` vs `0.3667` (`+0.0500`, `1/3`) | `51/22/0/0/0`, `0`, `0` | **`1`** |
| `052_R0_GSASNG_c03` (`0`) | `0` (`0.1000`) | `51/24/0/38/0` | `0.44/0.43/0.4800` (`0.4000`, `+0.0800`) | `—` | `—` | `0` |
| `052_R1_DSASSS_c03` (`0`) | `0` (`0.0800`) | `53/23/0/0/0` | `0.42/0.46/0.4800` (`0.3900`, `+0.0900`) | `—` | `—` | `0` |
| `052_R1_GSASNG_c03` (`0`) | `0` (`0.0800`) | `50/23/0/34/2` | `0.43/0.44/0.4700` (`0.3500`, `+0.1200`) | `—` | `—` | `0` |
| `052_R1_DSASSS_c08` (`0`) | `0` (`0.0800`) | `52/10/0/38/0` | `0.39/0.42/0.4100` (`0.3700`, `+0.0400`) | `—` | `—` | `0` |
| `099_R2_DSASSS_WT` (`0`) | `0` (`0.0800`) | `0/0/7/31/0` | `0.16/0.42/0.3300` (`0.1500`, `+0.1800`) | `—` | `—` | `0` |
| `099_R2_GSASNG_c03` (`0`) | `7` (`0.0800`) | `0/0/1/53/0` | `0.17/0.46/0.3200` (`0.1400`, `+0.1800`) | `—` | `—` | `0` |
| `ctl_052_m1_dead` (`1`) | `0` (`0.0900`) | `0/0/0/0/0` | `0.44/0.26/0.4400` (`0.4000`, `+0.0400`) | `—` | `—` | `0` |
| `ctl_052_m2_dead` (`1`) | `26` (`0.1600`) | `0/0/0/32/2` | `0.17/0.48/0.3500` (`0.1900`, `+0.1600`) | `—` | `0/0/3/33/0`, `0`, `1` | `0` |
| `ctl_052_double_null` (`1`) | `0` (`0.1500`) | `2/2/2/0/1` | `0.15/0.06/0.3500` (`0.2800`, `+0.0700`) | `—` | `—` | `0` |
| `ctl_099_double_null` (`1`) | `80` (`0.2300`) | `0/0/2/0/1` | `0.16/0.04/0.3500` (`0.1400`, `+0.2100`) | `—` | `—` | `0` |

- **Control calibration:** `4/4` controls (`ctl_052_m1_dead`, `ctl_052_m2_dead`, `ctl_052_double_null`, `ctl_099_double_null`) cleanly returned `full994_pass = 0`.
- **BB #2 attenuation (`052_R2_DSASSS_c03`):** `R2_mid` (`S1A,S39N`) successfully attenuated `bare` from `0.3800` (`R0_WT`) down to `0.3500` on `s1` (`0.3667 -> 0.3233` 3-seed `bare` mean), enlarging `Δ` from `+0.1000` to `+0.1300` while maintaining `50/23/0/33/0`.

---

## 4. Biophysical Discoveries & Caveats for Next Wave

1. **`full994_dual` (`N523+N624`, `1,509`–`1,517` tokens) — `0/4` `sel_ok = 1` on intact dual-glycan competition:**
   - `099_R2_DEg4v1_WT` and `099_R2_DEg3v6_WT` (both `WT_Gal3C` M1) jumped to `N523` (`m1_n523 = 32` and `63`, `m1_n624 = 0`, `m2_ctld = 71` and `8`, `clash_22A = 2`).
   - `052_R2_DSASSS_c03` (`g08_c03` M1) held Pocket #4 (`53/10`, `0` CTLD, `0` clashes) but M1 still swung to `N523` (`35`, `n624 = 0`); `052_R0_DSASSS_c03` held Pocket #4 (`51/22`, `0` clashes) with `m1_n624 = 0, m1_n523 = 0` (`n624_ipTM = 0.4000` vs `n523_ipTM = 0.0800`), whereas `ctl_052_m2_dead` showed `m1_n624 = 33, m1_n523 = 0, sel_ok = 1`.
   - Thus, while `099_R2_DEg4v1_WT` is `3/3`-seed robust on `full994_n624`, combining **`099` M2 + `g08_c03`/`g08_c08` M1** or refining `N523` clash/linker geometry on `full994_dual` remains critical before wet-lab freeze.
2. **C-Terminal `His6` (`GSGHHHHHH`) Tag Effect ([final_full994_panel_his6.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/final_full994_panel_his6.tsv)):**
   - `099_R2_DEg4v1_WT_His6` **passed Holo intact `full994_n624`** (`38/56/0/39`, `clash_22A = 0`, `ov = 0.4000`, `gly = 0.4800`), failing `his6_ok` solely on Gate B3 unliganded `apo` monomer self-contact (`his6_apo_intra_domain_contacts = 39 > 10`, `apo_pLDDT = 84.9700`) because the flexible C-terminal `GSGHHHHHH` tail curls back to contact M2.
   - `052_R2_DSASSS_c03_His6` retained Holo engagement (`49/23/0/33`, `ov = 0.4600`) with `clash_22A = 1` and `his6_apo_intra_domain_contacts = 26`.
   - **Actionable fix for next wave:** Place `His6` at the N-terminus (`HHHHHHGSG-`) or use a rigid helical `EAAAK` spacer (`EAAAKHHHHHH`) instead of flexible C-terminal `GSGHHHHHH`.
