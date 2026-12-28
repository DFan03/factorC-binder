# Wave 10 Full `DE-M1A` (`G=8 x P=12`) Report (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_de_m1a_full`
**Audits:** [audit_de_m1a_full_promoted_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/logs/audit_de_m1a_full_promoted_round.json) (`ACCEPTED`, exit `0`, `issue_count=0`) | [audit_de_m1a_full_summary_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/logs/audit_de_m1a_full_summary_round.json) (`ROUND_FAILED`, exit `2`, `g05_c07` `full994_clash_3A=1` + `BACKBONE_PSEUDOREPLICATION`)

---

**Full `DE-M1A` (`4,390 s` / `73.2 min`, `98` evaluated variants, Gen-3 gate `3/3` pass, Argon promoted `ACCEPTED` exit `0`) evolved two multi-antenna (`ma=2`) `A3G3F`-binding M1 champions (`g08_c03` and `g08_c08`) with `0` clashes on both `full_bare` and intact `full994`, `0` off-site `N523` contacts, and improved selectivity and bare-background margins over WT Gal3C.**

---

## 1. Run Overview & Pipeline Funnel (`UTC`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/timings.tsv), [de_m1a_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_report.json), [de_m1a_search_meta.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_search_meta.json), [de_m1a_designable_positions.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_designable_positions.json), [de_m1a_gen3_gate.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_gen3_gate.json), [de_m1a_generations.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_generations.tsv), [de_m1a_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_summary.tsv), [de_m1a_promoted.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_full/de_m1a_promoted.tsv).

- **Wall Time (`UTC`):** `4,390 s` (`73.2 min`) from `2026-11-28T06:27:54Z` to `2026-11-28T07:41:04Z` (`stage_de_m1a_gpu = 4,390 s`, `stage_report = 0 s`).
- **Search Space:** `11` outer-groove designable positions (`N30, N52, N54, R56, L65, N67, N68, G70, R71, E73, R112` on `WT_Gal3C_C173S`), keeping all `9` native Pro residues and `7` canonical sugar-binding pocket residues locked.
- **Funnel:** `G=8, P=12, ELITES=3, GEN3_GATE_GEN=3` -> `98` evaluated (`2` Gen-0 baselines + `96` DE variants across Gens 1-8) -> Gen-3 stop gate `3/3` passed -> `5` final validated rows (`de_m1a_summary.tsv`) -> `4` promoted rows (`de_m1a_promoted.tsv`), `2/3` evolved champions passing all gates (`de_m1a_pass = 1`: `g08_c03`, `g08_c08`).

---

## 2. Final Validated Comparison (`de_m1a_summary.tsv`)

| `design_id` (`mutation_set`) | `is_ctl` | `a3g3f` (`3-seed mean / min`) | `man3` / `a2g2f` (`Δ a2g2f`) | `ma` (`gal_L/M`) | `bare_S4` (`c45`) | `fitness` | `dual_n523/n624` | `full994` (`gly / prot`, `n624_c45`, `cl3`) | `apo_pLDDT` (`rmsd`) | `pass` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `WT_LECTIN-Gal3C-DE_g08_c03` (`N52M,L65A,R71F,E73D`) | `0` | `0.9100` (`0.9167 / 0.9100`) | `0.9100` / `0.7900` (`+0.1267`) | `2` (`30/3`) | `0.1300` (`38`) | `0.9135` | `0` / `0` | `0.3800 / 0.3200`, `38`, `0` | `92.09` (`0.2958 A`) | `1` |
| `WT_LECTIN-Gal3C-DE_g08_c08` (`N52I,L65Y,N68F,E73T`) | `0` | `0.9300` (`0.9100 / 0.8700`) | `0.9500` / `0.8300` (`+0.0800`) | `2` (`29/3`) | `0.1600` (`53`) | `0.9162` | `0` / `0` | `0.3800 / 0.2300`, `37`, `0` | `92.40` (`0.5007 A`) | `1` |
| `WT_LECTIN-Gal3C-DE_g05_c07` (`N54I,L65Y,R71N,E73D`) | `0` | `0.9300` (`0.8867 / 0.8200`) | `0.9300` / `0.8700` (`+0.0167`) | `2` (`29/3`) | `0.1400` (`45`) | `0.9320` | `4` / `0` | `0.3100 / 0.3200`, `32`, `1` | `91.13` (`0.6523 A`) | `0` |
| `WT_LECTIN-Gal3C-C173S_WT_masked` (`WT`) | `0` | `0.9200` (`0.9133 / 0.9100`) | `0.9400` / `0.8600` (`+0.0533`) | `1` (`27/0`) | `0.1800` (`55`) | `0.3636` | `10` / `0` | `0.3500 / 0.3400`, `42`, `1` | `92.47` (`0.2556 A`) | `0` |
| `WT_LECTIN-Gal3C-C173S-7A_ctl` (`7A`) | `1` | `0.2900` (`0.1433 / 0.0400`) | `0.1600` / `0.2700` (`-0.1267`) | `0` (`0/1`) | `0.2400` (`71`) | `-10.7300` | `0` / `0` | `0.0300 / 0.2000`, `0`, `0` | `80.16` (`1.8575 A`) | `0` |

### Key Gains Over `WT_masked` Baseline
- **`WT_LECTIN-Gal3C-DE_g08_c03` (`N52M,L65A,R71F,E73D`) (Primary Fusion M1 Lead):** Achieved multi-antenna Gal engagement (`ma=2`, `gal_L=30, gal_M=3, branch_JM=3`), highest 3-seed mean `A3G3F` (`0.9167`, `min=0.9100`), lowest bare `S4` background (`0.1300`, `bare_S4_prot_c45=38` vs `55` for WT), strongest `A3G3F - A2G2F` preference (`+0.1267` vs `+0.0533` WT, `a3g3f_minus_man3 = +0.0067`), `0` `N523` contacts in `dual_411_726`, and `0` clashes on `full_bare` and `full994` (`full994_glyco_ipTM = 0.3800`, `38` contacts).
- **`WT_LECTIN-Gal3C-DE_g08_c08` (`N52I,L65Y,N68F,E73T`) (Backup M1 Lead):** Multi-antenna (`ma=2`, `gal_L=29, gal_M=3`), `3-seed mean = 0.9100` (`min = 0.8700`), lowest `full994_prot_ipTM` (`0.2300` vs `0.3400` WT), `0` clashes on `full_bare` and `full994` (`0.3800`, `37` contacts), `0` `N523` contacts.
- **Negative Control Calibration:** `WT_LECTIN-Gal3C-C173S-7A_ctl` was cleanly rejected (`3-seed min = 0.0400`, `full_bare_clash_3A = 428`, `bare_S4_ipTM = 0.2400`, `full994_glyco_ipTM = 0.0300`).

---

## 3. Gen 0-8 Fitness Trajectory & Gen-3 Stop Gate

### Gen 0-8 Trajectory (`de_m1a_generations.tsv`)
| Generation | Evaluated | `ma=2` Valid | Top `design_id` (`mutation_set`) | `de_m1a_fitness` | `a3g3f_glyco_ipTM` | `bare_S4_ipTM` |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | `2` | `0` | `WT_LECTIN-Gal3C-C173S_WT_masked` (`WT`) | `0.3636` | `0.9200` | `0.1800` |
| `1` | `12` | `0` | `WT_LECTIN-Gal3C-DE_g01_c02` (`L65D`) | `0.3853` | `0.9200` | `0.1500` |
| `2` | `12` | `0` | `WT_LECTIN-Gal3C-DE_g02_c02` (`N54G,E73R`) | `0.3638` | `0.9100` | `0.1700` |
| `3` | `12` | `0` | `WT_LECTIN-Gal3C-DE_g03_c08` (`L65Y`) | `0.3888` | `0.9200` | `0.1700` |
| `4` | `12` | `0` | `WT_LECTIN-Gal3C-DE_g04_c02` (`L65Y,E73D`) | `0.4251` | `0.9300` | `0.1600` |
| `5` | `12` | `1` | `WT_LECTIN-Gal3C-DE_g05_c07` (`N54I,L65Y,R71N,E73D`) | `0.9320` | `0.9300` | `0.1400` |
| `6` | `12` | `0` | `WT_LECTIN-Gal3C-DE_g06_c08` (`L65Y,N68F,E73D`) | `0.4368` | `0.9400` | `0.1500` |
| `7` | `12` | `0` | `WT_LECTIN-Gal3C-DE_g07_c03` (`N52M,L65Y,E73D`) | `0.4578` | `0.9300` | `0.1700` |
| `8` | `12` | `2` | `WT_LECTIN-Gal3C-DE_g08_c08` (`N52I,L65Y,N68F,E73T`) | `0.9162` | `0.9300` | `0.1600` |

### Gen-3 Stop Gate (`de_m1a_gen3_gate.json`, `3/3` Passed)
| `design_id` | `min_seed_glyco_ipTM` | `bare_S4_ipTM` | `full_bare_clash_3A` | `a3g3f_minus_a2g2f` | `ma` | `gen3_elite_pass` |
| --- | --- | --- | --- | --- | --- | --- |
| `WT_LECTIN-Gal3C-DE_g03_c08` | `0.91` | `0.17` | `0` | `+0.07` | `1` | `true` |
| `WT_LECTIN-Gal3C-DE_g01_c02` | `0.87` | `0.15` | `0` | `+0.06` | `1` | `true` |
| `WT_LECTIN-Gal3C-DE_g03_c12` | `0.88` | `0.11` | `0` | `+0.07` | `1` | `true` |

---

## 4. Exact Sequences & Mutations (`0 Cys / 9 Native Pro / 0 Sequon`)

- **`WT_LECTIN-Gal3C-DE_g08_c03` (`N52M,L65A,R71F,E73D`):**
  `LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFEMENNRRVIVSNTKADNNWGFEDRQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEISKLGISGDIDLTSASYTMI`
- **`WT_LECTIN-Gal3C-DE_g08_c08` (`N52I,L65Y,N68F,E73T`):**
  `LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFEIENNRRVIVSNTKYDNFWGRETRQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEISKLGISGDIDLTSASYTMI`
- **Honest Caveat:** In `de_m1a_summary.tsv`, `g05_c07` (`full994_clash_3A = 1`, `de_m1a_pass = 0`) failed the whole-enzyme clash gate (`audit_de_m1a_full_summary_round.json` `ROUND_FAILED`), while the promoted set (`g08_c03`, `g08_c08`, `WT_masked`, `7A_ctl`) passed Argon `ACCEPTED` (`exit 0`, `issue_count = 0`).
