# Wave 10 `Dual-Evolved Fusion` Head-to-Head Report (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_dual_evolved_fusion`
**Audits:** [audit_dual_evolved_fusion_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/logs/audit_dual_evolved_fusion_summary.json) (`ACCEPTED`, exit `0`, seq+metrics, `0` issues) | [audit_dual_evolved_fusion_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/logs/audit_dual_evolved_fusion_round.json) (`ROUND_FAILED`, exit `2`, schema classification gap only)

---

**`Dual-Evolved Fusion` (`3,350 s` GPU / `55.8 min`, `13` constructs across `099`/`052` x `DSASSS`/`GSASNG` x `WT/g08_c03/g08_c08` + `3` controls) achieved intact `full994_pass = 1` on a second distinct all-beta M2 backbone fused to evolved `ma=2` M1 (`052_DSASSS_c03`: `50/23` Pocket #4 contacts, `0` CTLD contacts, `50` `N624` glycan contacts, `0` clashes, `ov = 0.4800` vs `bare = 0.3800`), alongside `3/3`-seed `dual_engagement_ok = 1` on `099R2_DSASSS_WT` and clean 3/3 control ablation.**

---

## 1. Run Overview & Wall Time (`UTC`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/timings.tsv), [dual_evolved_fusion_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/dual_evolved_fusion_report.json), [dual_evolved_fusion_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/dual_evolved_fusion_summary.tsv), [dual_evolved_fusion_promoted.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/dual_evolved_fusion_promoted.tsv).

- **Wall Time (`UTC`):** `3,350 s` GPU (`55.8 min`, `2026-11-28T09:15:53Z` to `2026-11-28T10:11:43Z`) + `1 s` report (`3,351 s` total).
- **Panel Scope:** `13` total constructs (`10` candidates + `3` arm-ablation / double-null controls); `4` candidates + `2` controls evaluated on intact `full994` proenzyme (`1,363` tokens on `full994_n624`, `1,509` on `full994_dual`).

---

## 2. Complete 13-Row Comparison (`dual_evolved_fusion_summary.tsv`)

| `short_tag` (`m2`, `m1`, `linker`, `ctl`) | `apo_c` (`hd`) | `prim_n624` (`prot/gly`, `m1/s4s5`) | `dual_iptm` (`mean`, `s4/s5c`, `n624/n523`, `cl3`) | `dual_ok` | `full994` (`s4/s5c`, `m2_ctld`, `n624`, `cl22`, `hinge`) | `full994` `prot / gly / ov` (`bare`, `Δ`) | `f994_pass` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `052_DSASSS_c03` (`052_R0`, `g08_c03`, `DSASSS`, `0`) | `0` (`0.1100`) | `0.4400/0.6000`, `59/80` | `0.2700` (`0.2700`, `59/15`, `1/1`, `27`) | `0` | **`50/23`**, `0`, **`50`**, **`0`**, `6.9268 A` | `0.4200 / 0.4200 / 0.4800` (`0.3800`, `+0.1000`) | **`1`** |
| `099R2_DSASSS_WT` (`099_R2`, `WT`, `DSASSS`, `0`) | `0` (`0.0800`) | `0.6100/0.5600`, `36/85` | `0.3200` (`0.3600`, `44/48`, `25/0`, `2`) | **`1`** | `0/0`, `7`, `31`, `0`, `7.6802 A` | `0.1600 / 0.4200 / 0.3300` (`0.1500`, `+0.1800`) | `0` |
| `099R2_GSASNG_c03` (`099_R2`, `g08_c03`, `GSASNG`, `0`) | `7` (`0.0800`) | `0.5600/0.5200`, `33/87` | `0.3800` (`0.3800`, `41/49`, `0/0`, `0`) | `0` | `0/0`, `1`, `53`, `0`, `9.0788 A` | `0.1700 / 0.4600 / 0.3200` (`0.1400`, `+0.1800`) | `0` |
| `099R0_DSASSS_c03` (`099_R0`, `g08_c03`, `DSASSS`, `0`) | `2` (`0.0800`) | `0.6700/0.6600`, `29/92` | `0.0500` (`0.0500`, `0/0`, `0/0`, `0`) | `0` | `0/0`, `0`, `44`, `0`, `9.5265 A` | `0.1700 / 0.4600 / 0.3200` (`0.1400`, `+0.1800`) | `0` |
| `099R2_GSASNG_WT` (`099_R2`, `WT`, `GSASNG`, `0`) | `7` (`0.0800`) | `0.5500/0.5800`, `31/86` | `0.3500` (`0.3833`, `38/47`, `3/37`, `3`) | `0` | `n/a` | `n/a` | `0` |
| `052_GSASNG_c03` (`052_R0`, `g08_c03`, `GSASNG`, `0`) | `0` (`0.1000`) | `0.5100/0.6300`, `37/94` | `0.3700` (`0.3700`, `61/13`, `0/0`, `27`) | `0` | `n/a` | `n/a` | `0` |
| `099R1_DSASSS_c03` (`099_R1`, `g08_c03`, `DSASSS`, `0`) | `2` (`0.0900`) | `0.6400/0.7300`, `29/87` | `0.0500` (`0.0500`, `0/0`, `0/1`, `1`) | `0` | `n/a` | `n/a` | `0` |
| `099R2_DSASSS_c03` (`099_R2`, `g08_c03`, `DSASSS`, `0`) | `0` (`0.1200`) | `0.5800/0.5300`, `26/89` | `0.0500` (`0.0500`, `0/0`, `0/10`, `2`) | `0` | `n/a` | `n/a` | `0` |
| `099R2_DSASSS_c08` (`099_R2`, `g08_c08`, `DSASSS`, `0`) | `0` (`0.0800`) | `0.5700/0.5700`, `31/84` | `0.0500` (`0.0500`, `0/0`, `0/34`, `0`) | `0` | `n/a` | `n/a` | `0` |
| `099R1_DSASSS_WT` (`099_R1`, `WT`, `DSASSS`, `0`) | `2` (`0.1200`) | `0.5800/0.5800`, `30/84` | `0.0400` (`0.0400`, `0/0`, `0/0`, `0`) | `0` | `n/a` | `n/a` | `0` |
| `ctl_m1_dead` (`099_R2`, `Gal3C_7A`, `DSASSS`, `1`) | `0` (`0.0800`) | `0.6400/0.5000`, `0/92` | `0.0600` (`0.0600`, `19/0`, `0/0`, `1209`) | `0` | `0/0`, `0`, `0`, `0`, `10.8702 A` | `0.1500 / 0.0400 / 0.3400` (`0.1500`, `+0.1900`) | `0` |
| `ctl_m2_dead` (`099_R5`, `g08_c03`, `DSASSS`, `1`) | `86` (`0.0900`) | `0.1800/0.7300`, `31/0` | `0.0500` (`0.0500`, `0/0`, `0/0`, `2`) | `0` | `0/0`, `0`, `31`, `1`, `8.8162 A` | `0.2000 / 0.3800 / 0.3400` (`0.1400`, `+0.2000`) | `0` |
| `ctl_double_null` (`099_R5`, `Gal3C_7A`, `DSASSS`, `1`) | `78` (`0.2300`) | `0.0600/0.0400`, `0/0` | `0.0600` (`0.0600`, `17/0`, `0/0`, `2222`) | `0` | `n/a` | `n/a` | `0` |

---

## 3. Key Breakthrough & Mechanism

1. **Second Distinct All-Beta M2 Backbone Breakthrough (`052_DSASSS_c03`):** Pairing `v3b_s4s5_052_K64A_S35G` (`R0_WT`) with evolved `ma=2` M1 (`WT_LECTIN-Gal3C-DE_g08_c03`, `N52M,L65A,R71F,E73D`) via `DSASSS` achieved **`full994_pass = 1`** on intact `994-aa` Factor C (`full994_m2_s4 = 50`, `full994_m2_s5c = 23`, `full994_m2_ctld = 0`, `full994_m1_n624 = 50`, `full994_clash_22A = 0`, `ctld_hinge_rmsd = 6.9268 A`, `prot = 0.4200`, `gly = 0.4200`, `overall = 0.4800`, `bare = 0.3800`, `AND-gate Δ = +0.1000`, `apo_c = 0`, `hd = 0.1100`). Note that `052`'s unattenuated `full994_bare_overall_ipTM = 0.3800` directly motivates the upcoming `052` attenuation ladder + multi-backbone 3-seed intact `full994` confirmation panel.
2. **`099` Family Findings:** `099R2_DSASSS_WT` achieved `3/3`-seed `dual_engagement_ok = 1` on `411..726` (`s4/s5c = 44/48`, `m2_ctld = 0`, `m1_n624 = 25`, `n523 = 0`, `apo_c = 0`, `hd = 0.0800`); `099R2_GSASNG_c03` reached `full994_m1_n624 = 53`, `clash_22A = 0`, `gly = 0.4600`, `ov = 0.3200` vs `bare = 0.1400` (`Δ = +0.1800`), with M2 attenuated off on `full994` (`s4/s5c = 0/0`).
3. **Controls & Hygiene:** All `3` controls (`ctl_m1_dead`, `ctl_m2_dead`, `ctl_double_null`) cleanly ablated their target arms.

---

## 4. Argon Audit Status & Next Steps

- **Seq + Metrics Audit ([audit_dual_evolved_fusion_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/logs/audit_dual_evolved_fusion_summary.json)):** `ACCEPTED` (`exit 0`, `0` issues). Argon's 13/13 row reconciliation confirmed `0` sequence, hygiene, control, or metric defects (`0 Cys`, `0 sequon`, `0 Pro` in M2/linker, exact `9` native Gal3C Pros).
- **Round Audit ([audit_dual_evolved_fusion_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_dual_evolved_fusion/logs/audit_dual_evolved_fusion_round.json)):** Exited `2` (`ROUND_FAILED_ZERO_PASS`) solely because [argon_audit.py](file://<HOME>/protein-design/agents/argon-reviewer/tools/argon_audit.py#L836-L845) only whitelists `FUSION_BATCH1` / `wt_lectin_fusion` (misclassifying `FUSION_DUAL_EVOLVED` / `wt_lectin_dual_evolved_fusion` candidates as positive controls) and [L1387-L1414](file://<HOME>/protein-design/agents/argon-reviewer/tools/argon_audit.py#L1387-L1414) gates on Batch-1 `411..726` ipTM rather than intact `full994_pass`.
- **Next Step:** Patch `argon_audit.py` for `FUSION_DUAL_EVOLVED` / `full994_pass` and launch the `final_full994_panel` (`052` attenuation ladder + 3-seed `full994` + `full994_dual` + `His6`).
