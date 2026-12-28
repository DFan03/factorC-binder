# Wave 10 `Wet-Lab Polish` Report (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_wetlab_polish`
**Argon Audits (all `ACCEPTED`, exit `0`, `0` issues):** [audit_wetlab_polish_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/logs/audit_wetlab_polish_summary.json) | [audit_wetlab_polish_his6.json](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/logs/audit_wetlab_polish_his6.json) | [audit_wetlab_polish_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/logs/audit_wetlab_polish_round.json)

---

**`wave10_wetlab_polish` (`4,022 s` / `67.0 min`, `2026-11-28T12:34:53Z`–`13:41:55Z` UTC) delivered `3/6` new intact `full994_pass = 1` hits across both M2 backbones — including the first `099` + evolved `ma=2` M1 intact pass (`099_R1_DEg4v1_c08`: `41/60/0/39/0`, `ov = 0.3800` vs `bare = 0.2000`, `Δ = +0.1800`) alongside `099_R1_DEg4v1_WT` (`36/56/0/41/0`, `Δ = +0.2500`) and `052_R2_DSASSS_WT` (`51/22/0/42/0`, `Δ = +0.1100`) — demonstrated `6/6` positive `N624 > N523_only` clinical specificity (`Δ = +0.1100..+0.1800`, completely unlocking `099` Pocket #4 when only `N523` is glycosylated), and showed that N-terminal / rigid-helical / `LE`-`His6` tags cause `tag_c = 39–52` apo brushing across `24/24` seeds (favoring tagless / cleavable or neutral short C-terminal `GSGHHHHHH`).**

---

## 1. Runtime Breakdown (`UTC`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/timings.tsv), [wetlab_polish_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/wetlab_polish_report.json).

- **Total wall time:** `4,022 s` (`67.0 min`), `2026-11-28T12:34:53Z` to `2026-11-28T13:41:55Z` (`dry_check`: `0 s`; `stage_polish_gpu`: `4,022 s`; `stage_report`: `0 s`).
- **Panel scope:** `16` constructs (`8` Part A `His6` variants + `6` Part B `N523`-resistant `099_R1`/`g08_c03`/5-aa linker screens + `2` controls) plus `3` baseline champions evaluated on `full994_n523_only`.

---

## 2. Part B Intact `full994_n624` Screen & Controls (`wetlab_polish_summary.tsv`)

Source: [wetlab_polish_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/wetlab_polish_summary.tsv).

| `short_tag` (`ctl`) | `apo_c` (`hd`) | `s4/s5c/ctld/n624/cl22` | `prot / gly / ov` (`bare`, `Δ`) | `n523_only` `ov` (`Δ`) | `dual` (`s4/s5c/ctld/n624/n523`, `cl22`, `sel`) | `pass` |
| --- | --- | --- | --- | --- | --- | --- |
| **`099_R1_DEg4v1_WT`** (`0`) | `5` (`0.1100`) | **`36/56/0/41/0`** | `0.33/0.41/`**`0.3900`** (`0.1400`, **`+0.2500`**) | `0.2700` (`+0.1200`) | `0/0/137/0/28`, `1`, `0` | **`1`** |
| **`099_R1_DEg4v1_c08`** (`0`) | `5` (`0.0700`) | **`41/60/0/39/0`** | `0.31/0.46/`**`0.3800`** (`0.2000`, **`+0.1800`**) | `0.2300` (`+0.1500`) | `0/0/0/0/0`, `3`, `0` | **`1`** |
| **`052_R2_DSASSS_WT`** (`0`) | `0` (`0.1000`) | **`51/22/0/42/0`** | `0.41/0.39/`**`0.4700`** (`0.3600`, **`+0.1100`**) | `0.3200` (`+0.1500`) | `53/23/0/0/0`, `0`, `0` | **`1`** |
| `099_R1_DEg4v1_c03` (`0`) | `5` (`0.0800`) | `0/0/1/46/0` | `0.17/0.45/0.3100` (`0.1400`, `+0.1700`) | `—` | `—` | `0` |
| `099_R2_GSASG5_WT` (`0`) | `16` (`0.0600`) | `37/54/0/39/0` | `0.30/0.50/0.3700` (`0.1600`, `+0.2100`) | `—` | `—` | `0` |
| `052_R2_DSASS5_c03` (`0`) | `0` (`0.1800`) | `52/24/0/38/2` | `0.43/0.43/0.4800` (`0.3900`, `+0.0900`) | `—` | `—` | `0` |
| `ctl_099R1_m1_dead` (`1`) | `8` (`0.0900`) | `0/0/0/0/3` | `0.17/0.04/0.3400` (`0.1700`, `+0.1700`) | `—` | `—` | `0` |
| `ctl_099R5_double_null` (`1`) | `80` (`0.2300`) | `0/0/2/0/1` | `0.16/0.04/0.3500` (`0.1400`, `+0.2100`) | `—` | `—` | `0` |

- **New M1+M2 compatibility milestone:** `099_R1_DEg4v1_c08` (`v3b_s4s5_099_R1_mild` + `GSASNG` + evolved `ma=2` `g08_c08`) is the **first intact `full994_pass = 1` fusion pairing BB #1 `099` with an evolved `DE-M1A` M1 module** (`41/60/0/39/0`, `0` clashes, `hd = 0.0700`).
- **Control ablation:** Both `ctl_099R1_m1_dead` and `ctl_099R5_double_null` cleanly failed (`full994_pass = 0`, `m1_n624 = 0`, `gly = 0.0400`).

---

## 3. Clinical `full994_n523_only` Specificity (`6/6` Positive `N624 > N523_only`)

Source: [wetlab_polish_n523_specificity.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/wetlab_polish_n523_specificity.tsv).

| `short_tag` | `panel_part` | `full994_n624` `ov` | `n523_only` `ov` (`prot / gly`) | `N624 - N523_only` `Δ` | `n523_only` `s4/s5c/ctld/n523/cl22` | `hinge` (`A`) |
| --- | --- | --- | --- | --- | --- | --- |
| **`099_R2_DEg4v1_WT`** | `baseline_champion` | `0.4600` | `0.2800` (`0.16/0.44`) | **`+0.1800`** | **`0/0/0/46/0`** | `9.0629` |
| **`052_R2_DSASSS_c03`** | `baseline_champion` | `0.4800` | `0.3100` (`0.32/0.46`) | **`+0.1700`** | `55/24/0/33/0` | `7.4001` |
| **`099_R1_DEg4v1_c08`** | `part_b_n523_screen` | `0.3800` | `0.2300` (`0.17/0.40`) | **`+0.1500`** | **`0/0/0/45/0`** | `9.0983` |
| **`052_R2_DSASSS_WT`** | `part_b_n523_screen` | `0.4700` | `0.3200` (`0.33/0.46`) | **`+0.1500`** | `57/22/0/36/1` | `7.2208` |
| **`099_R1_DEg4v1_WT`** | `part_b_n523_screen` | `0.3900` | `0.2700` (`0.16/0.46`) | **`+0.1200`** | **`0/0/0/37/3`** | `9.7530` |
| **`099_R2_DEg3v6_WT`** | `baseline_champion` | `0.3900` | `0.2800` (`0.16/0.44`) | **`+0.1100`** | **`0/0/0/51/0`** | `9.0070` |

- **Mechanistic avidity switch:** All `4/4` `099` constructs completely unlocked Pocket #4 (`s4 = 0, s5c = 0`) when only `N523` was glycosylated, proving that avidity-locked dual engagement requires the `N624` glycan in cis; both `052_R2` constructs (`DSASSS_c03`, `DSASSS_WT`) likewise dropped `-0.1700` / `-0.1500` overall ipTM (`0.4800 -> 0.3100`, `0.4700 -> 0.3200`).

---

## 4. Part A `His6` Tag Placement & Construct Engineering (`0/8` `his6_ok = 1`)

Source: [wetlab_polish_his6.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_wetlab_polish/wetlab_polish_his6.tsv).

| `short_tag` | `tag_pos` / `tag_seq` | `apo` `s1/s2/s3` (`min / mean`, `tag_c`) | `holo` `s4/s5c/ctld/n624/cl22` | `holo` `ov` vs `bare` (`Δ`) | `his6_ok` |
| --- | --- | --- | --- | --- | --- |
| `099_DEg4v1_N_His6` | `N` / `MHHHHHHGSG` | `109/148/208` (`109 / 155.00`, `40`) | `—` | `—` | `0` |
| `099_DEg4v1_C_RigidHis6` | `C` / `EAEAAAKHHHHHH` | `43/127/134` (`43 / 101.33`, `52`) | `0/0/12/38/2` | `0.3300 vs 0.1500 (+0.1800)` | `0` |
| `099_DEg4v1_C_LEHis6` | `C` / `LEHHHHHH` | `46/96/218` (`46 / 120.00`, `39`) | `0/0/0/36/0` | `0.3200 vs 0.1600 (+0.1600)` | `0` |
| `099_DEg3v6_N_His6` | `N` / `MHHHHHHGSG` | `111/113/143` (`111 / 122.33`, `43`) | `—` | `—` | `0` |
| `099_DEg3v6_C_RigidHis6` | `C` / `EAEAAAKHHHHHH` | `127/134/185` (`127 / 148.67`, `51`) | `—` | `—` | `0` |
| `052_R2_C_RigidHis6` | `C` / `EAEAAAKHHHHHH` | `23/23/66` (`23 / 37.33`, `41`) | `51/23/0/41/2` | `0.4600 vs 0.3500 (+0.1100)` | `0` |
| `052_R2_C_LEHis6` | `C` / `LEHHHHHH` | `27/43/74` (`27 / 48.00`, `46`) | `50/23/0/0/0` | `0.4500 vs 0.3700 (+0.0800)` | `0` |
| `052_R0_C_RigidHis6` | `C` / `EAEAAAKHHHHHH` | `31/17/71` (`17 / 39.67`, `41`) | `49/23/0/40/2` | `0.4700 vs 0.3300 (+0.1400)` | `0` |

- **Takeaway:** Every tested `MHHHHHHGSG-`, `-EAEAAAKHHHHHH`, and `-LEHHHHHH` variant exhibited `tag_c = 39–52` apo domain brushing across all `24` seeds (`apo_intra_min = 17–127`), whereas neutral short C-terminal `GSGHHHHHH` (`wave10_final_full994_panel`) passed Holo cleanly on `099_R2_DEg4v1_WT_His6` (`38/56/0/39/0`, `ov = 0.4000`, `gly = 0.4800`). Untagged / protease-cleavable expression or short C-terminal `GSGHHHHHH` (with 3-seed apo/holo confirmation) is therefore the cleanest wet-lab construct strategy.
