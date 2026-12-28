# Factor C (UniProt P28175): Site N624 Stage-1 Binder Conclusion & Delivery Summary

**Status (2026-11-24 UTC): CONCLUDED (Expression-Ready `His6`-Tagged Delivery Built & Synced).** All Stage-1 design, benchmarking, and terminal `His6`-tag validation waves for unglycosylated **Asn624 (`N624`, Sushi 4 domain)** are complete (`9,420` RFD4 backbones and `9,359` untagged AF3 complexes across `v1`, `v2`, `v2_soluble`, `v3`, `v4_big`, and `v4_rfd4raw`, followed by `216` Stage 1–4 AF3 tag oracles + `9` Stage-5 hydrophilic-helix rescue constructs). A single merged bilingual wet-lab delivery package (`ready_to_test/N624-B02_2026-11-24/`, `56` files) consolidates all **16 final N624 candidates + 16 matched `-ctl` interface-scrambled negative controls (`32` full-length `His6`-tagged expression sequences total)** across **8 distinct scaffolds (`BB01`, `BB02`, `BB23`–`BB28`, including separately labeled pre-MPNN `RFD4-25A`)**.

---

## 1. Methodological Evolution (`v1 -> v2 -> v3 -> v4 + v4_rfd4raw -> histag_full`)

| Cohort | Run Directory (Server) | Generator & Target | Sequence Engine | AF3 Oracles | Intact & Buried (`>=75%`) | Final Winners | Core Lesson |
|---|---|---|---|---:|---:|---:|---|
| **v1** | `2026-11-20_N624_big` | RFD4 on isolated `Sushi4` (`574–636`, boundary hotspots `574,575`) | Standard ProteinMPNN (`0 C/P`) | 7,704 | 4 strictly neck-clean picks | **1** (`BB02-A`) + **1** (`BB01-A`, Stage-5 `N_hlx12_sol` + waiver) | 95.9% collided with `565–573` neck / CTLD upon whole-enzyme grafting. |
| **v2** | `2026-11-23_N624_v2_sprint` + `s4_rescue` | RFD4 on intact `arm2` (`436–650`, interior hotspots `598–628`) | Standard ProteinMPNN (`0 C/P`, `Ala<=25%`, `0 N-X-S/T`) | 223 | 2 (`0.90%`) | **1** (`BB23-A`, `0.45%`) | `arm2` RFD4 raised intact cleanliness **14×** (`57.7%`); `60–100 aa` doubled raw yield; clean `Sushi4` AF3 + `arm2` competition avoided hydrophobic interdomain decoys. |
| **v3** | `2026-11-23_N624_v3_native` | Same 45 `v2` `arm2` survivors | Pre-MPNN RFD4 (`g1,g2a`) + C/P point repair (`g2b,g3`) | 71 | 0 (`0.0%`) | **0** (`0.0%`) | At small sample size (`45` BBs), native/point-repaired RFD4 folded as monomers (`0.89 Å` median) but gave `0/71` intact on-site complexes. |
| **v2_soluble** | `2026-11-23_N624_v2_soluble` | Same 45 `v2` `arm2` survivors | **SolubleMPNN** (`0 C/P`, `Ala<=25%`, `0 N-X-S/T`) | 268 | 5 (`1.87%`) | **3 shipped** (`BB23-B,C; BB24-A`; `BB24-B` dropped post-tag) | Head-to-head on identical BBs: `+20%` clean non-sequon sequences, `2.5×` buried passers, and **`4×` CTLD-resistant winners** before tag-gating dropped `BB24-B`. |
| **v4_big** | `2026-11-23_N624_v4_big` | RFD4 on `arm2` (`436–650`, `60–100 aa`, `1,050` BBs -> `230` survivors) | **SolubleMPNN-only** (`0 C/P`, `Ala<=25%`, `0 N-X-S/T`) | 900 | **27** (`3.00%`) | **9** (`BB25-A..E, BB26-A..B, BB27-A, BB28-A`, `1.00%`) | Strict pre-relax & post-relax `SASA >= 75%` + 4-model intact gates (`27/27` monomer fold OK, `27/27` ReGlyco `6/6` blocked). |
| **v4_rfd4raw** | `2026-11-24_N624_v4_rfd4raw` | `193` `0-Cys` pre-MPNN RFD4 structures from `v4_big` (`40` `0C_0P` + `153` `0C_hasP`) | **Unmodified pre-MPNN RFD4** (`0 Cys`; labeled separately) | 193 | **4** (`2` `0C_0P` + `2` `0C_hasP`, `2.07%`) | **1** (`RFD4-25A` in `0C_hasP`, `0.52%`) | Shows unmodified Cys-free RFD4 sequences can pass all complex, monomer, CTLD-competition, ReGlyco, and whole-enzyme clash gates (`RFD4-25A`), while SolubleMPNN multiplies CTLD-resistant yield `9×` (`9` vs `1`) and removes Pro/sequons. |
| **histag_full** | `2026-11-24_N624_histag_full` | `17` B02 candidates + `16` final `-ctl`s (`GGGSGGGS+HHHHHH` + Stages 2–5 rescue) | Paired 3-oracle AF3 + linker / SolubleMPNN junction & helix rescue (`0 new C/P/sequon`) | **216** + `9` Stage-5 (`27`) + `ctl` | **`16 / 17` strict** (`12` primary + `3` Stage-4 + `1` Stage-5 `BB01-A`) | **16 designs + 16 `-ctl`** (`BB24-B` dropped; `16/16` `-ctl` `ok`; `96/96` ReGlyco blocked) | Tag polarity is scaffold-specific (`6` N-His, `6` C-His primary; `BB25-C,E`, `RFD4-25A` C-rescued; `BB01-A` rescued by `N_hlx12_sol` with core `boltz_ctld_ca38=1` waiver; `BB24-B` failed Stage 5 and dropped). |

---

## 2. Final Consolidated `His6`-Tagged Delivery Roster (`N624-B02_2026-11-24`, 16 Designs + 16 `-ctl` Controls)

Every shipped sequence in `ready_to_test/N624-B02_2026-11-24/` **already contains its AF3-validated N- or C-terminal `His6` + linker/cap tag intact** (matched on every `-ctl` control; do NOT append an extra tag during gene synthesis or cloning) and includes flat `.pse` 3D PyMOL sessions in `design/` (`16` `.pse` + `summary.tsv`), `control/` (`16` `.pse` + `summary.tsv`), and `whole_enzyme/` (`16` `.pse` + `summary.tsv`). Values below match [N624-B02_2026-11-24_metrics.tsv](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_metrics.tsv), [histag_decision_report.tsv](file://<HOME>/Desktop/protein-design/results/N624_histag_full/histag_decision_report.tsv), and [whole_enzyme_pse/summary.tsv](file://<HOME>/Desktop/protein-design/results/N624_histag_full/whole_enzyme_pse/summary.tsv):

| Delivery Code | Design ID | Cohort | Tag Variant | Core -> Shipped Len (aa) | Pro / Sequon | S4 pLDDT | S4 ipTM | S4 ipSAE | Core RMSD (Å) | `E_N624_10A` | Glycan Block | Whole-Enz Clash<3Å |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`BB25-A`** | `arm2_shard8_binder_14_sol5` | `v4_big` (SolubleMPNN) | `C_his` | `98 -> 113` | `0P / 0seq` | 91.79 | **0.8500** | **0.6532** | 1.4458 | -6.139 | 0.43 | **0** |
| **`RFD4-25A`** | `rfd4raw_0cp_arm2_shard8_binder_14` | **`v4_rfd4raw` (Pre-MPNN)** | `C_his_junc2` | `98 -> 113` | **`2P / 1seq`** | **93.44** | **0.8500** | **0.6425** | 0.8448 | -5.147 | **0.48** | **0** |
| **`BB01-A`** | `s14_binder_20_s14` | `v1` (Standard ProteinMPNN, B01) | `N_hlx12_sol` (`EEEKKKEEEKKK`) | `91 -> 112` | `0P / 1seq` | 91.59 | 0.8100 | 0.5636 | 1.1638 | -5.523 | 0.15 | 5 |
| **`BB02-A`** | `s15_binder_22_s7` | `v1` (Standard ProteinMPNN, B01) | `C_his` | `84 -> 99` | `0P / 0seq` | 90.99 | 0.7900 | 0.5451 | 1.7883 | -7.160 | 0.35 | **0** |
| **`BB23-A`** | `arm2_shard5_binder_10_s9` | `v2` (Standard ProteinMPNN, B01) | `N_his` | `64 -> 79` | `0P / 0seq` | 89.46 | 0.7700 | 0.5490 | 1.2131 | **-9.597** | 0.27 | 3 |
| **`BB23-B`** | `arm2_shard5_binder_10_sol3` | `v2_soluble` (SolubleMPNN) | `N_his` | `64 -> 79` | `0P / 0seq` | 88.32 | 0.7700 | 0.5182 | 1.3333 | -2.138 | 0.31 | **0** |
| **`BB26-A`** | `arm2_shard6_binder_9_sol1` | `v4_big` (SolubleMPNN) | `C_his` | `60 -> 74` | `0P / 0seq` | 89.89 | 0.7700 | 0.5296 | 1.1462 | -7.949 | 0.32 | 3 |
| **`BB26-B`** | `arm2_shard6_binder_9_sol6` | `v4_big` (SolubleMPNN) | `C_his` | `60 -> 74` | `0P / 0seq` | 91.35 | 0.7500 | 0.4078 | **0.5206** | -7.330 | 0.28 | 5 |
| **`BB27-A`** | `arm2_shard15_binder_13_sol2` | `v4_big` (SolubleMPNN) | `N_his` | `91 -> 106` | `0P / 0seq` | 88.76 | 0.7100 | 0.2432 | 0.5901 | -6.634 | 0.40 | 2 |
| **`BB23-C`** | `arm2_shard5_binder_10_sol8` | `v2_soluble` (SolubleMPNN) | `N_his` | `64 -> 79` | `0P / 0seq` | 83.13 | 0.6800 | 0.4119 | 2.3136 | -7.680 | 0.29 | **0** |
| **`BB28-A`** | `arm2_shard13_binder_47_sol1` | `v4_big` (SolubleMPNN) | `C_his` | `73 -> 87` | `0P / 0seq` | 88.96 | 0.6400 | 0.3013 | 0.9497 | -4.633 | 0.42 | 6 |
| **`BB25-B`** | `arm2_shard8_binder_14_sol4` | `v4_big` (SolubleMPNN) | `C_his` | `98 -> 113` | `0P / 0seq` | 86.89 | 0.6200 | 0.1686 | 1.3005 | -4.653 | 0.42 | **0** |
| **`BB25-D`** | `arm2_shard8_binder_14_sol8` | `v4_big` (SolubleMPNN) | `N_his` | `98 -> 113` | `0P / 0seq` | 85.30 | 0.5000 | 0.0260 | 0.9660 | -5.844 | 0.45 | **0** |
| **`BB25-E`** | `arm2_shard8_binder_14_sol6` | `v4_big` (SolubleMPNN) | `C_his_junc1` | `98 -> 113` | `0P / 0seq` | 84.83 | 0.4900 | 0.0612 | 2.0456 | -5.275 | 0.45 | **0** |
| **`BB25-C`** | `arm2_shard8_binder_14_sol2` | `v4_big` (SolubleMPNN) | `C_short_gs` | `98 -> 107` | `0P / 0seq` | 86.57 | 0.4800 | 0.0503 | 1.0458 | -5.014 | 0.45 | **0** |
| **`BB24-A`** | `arm2_shard4_binder_6_sol8` | `v2_soluble` (SolubleMPNN) | `N_his` | `84 -> 99` | `0P / 0seq` | 84.90 | 0.4700 | 0.0213 | 2.3230 | -2.087 | 0.40 | 3 |

*(Note: `BB24-B` was dropped after failing all 3 Stage-5 hydrophilic-helix rescue constructs (`core_rmsd = 2.8120–3.4758 Å`, `helix_pLDDT = 48.76–50.26`); backbone `BB24` remains represented by strict passer `BB24-A`. To ship a smaller subset, edit [handover_keep_N624-B02.txt](file://<HOME>/Desktop/protein-design/results/N624_big/picks/handover_keep_N624-B02.txt) and run `bash scripts/handover/run_all.sh`.)*

---

## 3. Deliverable Index

- **Personal Interactive v1–v4 Comparison HTML:** [N624_v1_to_v4_comparison.html](file://<HOME>/Desktop/protein-design/docs/N624_v1_to_v4_comparison.html)
- **Merged Concluding Wet-Lab Delivery Package (`N624-B02_2026-11-24`, `56` files):**
  - Bilingual PDFs: [N624-B02_2026-11-24_handover_EN.pdf](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_handover_EN.pdf) & [N624-B02_2026-11-24_handover_ZH.pdf](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_handover_ZH.pdf)
  - Intact `His6`-tagged sequence Excels: [N624-B02_2026-11-24_sequences_EN.xlsx](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_sequences_EN.xlsx) & [N624-B02_2026-11-24_sequences_ZH.xlsx](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_sequences_ZH.xlsx)
  - Metrics & flat 3D `.pse` folders (`0` `pse/` subdirectories): [N624-B02_2026-11-24_metrics.tsv](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_metrics.tsv), [design/](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/design/), [control/](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/control/), and [whole_enzyme/](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/whole_enzyme/) (`16` `.pse` + `summary.tsv` in each)
  - Earlier 3-design snapshot preserved untouched at `ready_to_test/N624-B01_2026-11-23/`
- **Per-Run Technical Reports:**
  - `histag_full` (`216` Stage 1–4 + `9` Stage-5 hydrophilic-helix AF3 oracles): [HISTAG_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_histag_full/HISTAG_REPORT.md) · [N624_histag_af3_spec.md](file://<HOME>/Desktop/protein-design/docs/N624_histag_af3_spec.md)
  - `v4_big` (`SolubleMPNN` production): [V4_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_v4_big/V4_REPORT.md)
  - `v4_rfd4raw` (`0-Cys` pre-MPNN RFD4): [RFD4RAW_SUMMARY.md](file://<HOME>/Desktop/protein-design/results/N624_v4_rfd4raw/RFD4RAW_SUMMARY.md) · [V4_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_v4_rfd4raw/V4_REPORT.md)
  - `v2_soluble` vs standard ProteinMPNN: [SOLUBLE_VS_VANILLA_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_v2_soluble/SOLUBLE_VS_VANILLA_REPORT.md)
  - `v3` native / C,P-point repair: [V3_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_v3_native/V3_REPORT.md)
  - `v2` sprint & rescue: [SPRINT_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_v2_sprint/SPRINT_REPORT.md) · [RESCUE_REPORT.md](file://<HOME>/Desktop/protein-design/results/N624_v2_sprint/RESCUE_REPORT.md)
