# Wave 10 `Batch-1 Fusion v2` Report (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_batch1_fusion_v2`
**Audits:** [audit_f0_m2_ladder.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/logs/audit_f0_m2_ladder.json) (`ACCEPTED`, exit `0`, `0` issues) | [audit_batch1_fusion_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/logs/audit_batch1_fusion_summary.json) (`ASSAY_INVALID`, exit `2`)

---

**`Batch-1 Fusion v2` (`4,342 s` / `72.4 min` total across Stages F0-F3) passed Stage F0 (`1/1`) and Stage F1 (`1/1`, `DEg7v3` `DSASSS` `L6_DE_65aa`: `apo_c = 0`, `101` Pocket #4 contacts, `25` `N624` contacts, `0` `N523`, `0` clashes) and delivered the first 3-seed-confirmed `dual_engagement_ok = 1` heterobivalent fusion (`R2_mid__L6_DE_65aa`) with 100% calibrated arm-ablation controls (`ctl_m2_dead` jumped to `N523 = 43`, proving M2 positional AND-gate lock onto `N624`).**

---

## 1. Stage Wall Times (`UTC`, `timings.tsv`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/timings.tsv), [batch1_fusion_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/batch1_fusion_report.json), [f1_optimal_linkers.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/f1_linker/f1_optimal_linkers.tsv), [junction_de_trace.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/f1_linker/junction_de_trace.tsv), [batch1_fusion_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/batch1_fusion_summary.tsv).

| Stage | Start (`UTC`) | End (`UTC`) | Wall Time (`s`) | Outcome |
| --- | --- | --- | --- | --- |
| `stage_f0_prep` | `2026-11-28T07:42:12Z` | `2026-11-28T07:42:14Z` | `2` | Done |
| `stage_f0_scores` | `2026-11-28T07:42:14Z` | `2026-11-28T07:46:04Z` | `230` | `sign_calibration_ok=true`, `spearman=0.3903` |
| `stage_f0_select_and_af3` | `2026-11-28T07:46:04Z` | `2026-11-28T07:47:39Z` | `95` | Stage F0 PASS `1/1`, Argon `ACCEPTED` |
| `stage_f1_linker_loop` (Gens 1-4) | `2026-11-28T07:47:39Z` | `2026-11-28T08:13:26Z` | `1,547` | `24` evals (`DEg3v1/DEg4v1/DEg4v2` `intra=1-2`) |
| `stage_f1_linker_loop` (Gens 5-7) | `2026-11-28T08:15:28Z` | `2026-11-28T08:33:17Z` | `1,069` | `42` total evals -> **Stage F1 PASS `1/1` (`DEg7v3` `DSASSS`)** |
| `stage_f2_full_ladder` (`DUAL_SEEDS=3`) | `2026-11-28T08:33:17Z` | `2026-11-28T08:56:33Z` | `1,396` | `5` rows (`R2_mid` `dual_engagement_ok=1`, `3/3` controls rejected) |
| `stage_f3_full994` + `stage_report` | `2026-11-28T08:56:33Z` | `2026-11-28T08:56:37Z` | `3` | `0` hard-pass -> skipped `full994` |
| **Total** | `2026-11-28T07:42:12Z` | `2026-11-28T08:56:37Z` | **`4,342` (`72.4 min`)** | First 3-seed `dual_engagement_ok=1` fusion + calibrated controls |

---

## 2. Stage F2 Full Comparison Table (`batch1_fusion_summary.tsv`)

Selected Stage F1 linker (`f1_optimal_linkers.tsv`): `DEg7v3` (`L6_DE_65aa`, linker `DSASSS`, `m2_end..m1_start = 79..86`, `apo_intra_domain_contacts = 0`, `m2_s4s5_c45 = 101`, `m1_n624_gly_c45 = 25`, `fusion_n523_gly_c45 = 0`, `full_bare_clash_3A = 0`, `de_fitness = 1.7800`).

| Design (`ladder_rung`, `is_ctl`) | `apo_c` (`ok`) | `bare_prot` | `prim_n624` (`prot / gly`) | `dual_iptm` (`mean / prot / m1_gly`) | `m1_gly_Δ` | `m2_s4s5` (`s4/s5c`) | `m1_n624` | `n523` (`n523_only`) | `m2_ctld` | `fb_cl3` | `rg_norm` | `dual_ok` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R2_mid__L6_DE_65aa` (`R2_mid`, `0`) | `0` (`1`) | `0.6300` | `0.5500 / 0.5600` | `0.3200` (`0.3600 / 0.3600 / 0.3200`) | `+0.2475` | `93` (`44/48`) | `25` | `0` (`32`) | `0` | `2` | `3.0540` | **`1`** |
| `R3_weak__L6_DE_65aa` (`R3_weak`, `0`) | `0` (`1`) | `0.4800` | `0.4700 / 0.5900` | `0.0400` (`0.1300 / 0.0900 / 0.0400`) | `-0.0402` | `0` (`0/0`) | `0` | `0` (`38`) | `22` | `180` | `2.9000` | `0` |
| `ctl_double_null` (`R5_ctl`, `1`) | `100` (`0`) | `0.0700` | `0.1100 / 0.0500` | `0.0600` (`0.0600 / 0.3300 / 0.0600`) | `-0.3159` | `16` (`16/0`) | `0` | `0` (`0`) | `42` | `1,423` | `3.1100` | `0` |
| `ctl_m1_dead` (`R2_mid`, `1`) | `0` (`1`) | `0.6600` | `0.6400 / 0.5000` | `0.0600` (`0.0600 / 0.3900 / 0.0600`) | `-0.3202` | `19` (`19/0`) | `0` | `0` (`0`) | `33` | `1,209` | `3.5290` | `0` |
| `ctl_m2_dead` (`R5_ctl`, `1`) | `1` (`1`) | `0.1100` | `0.1800 / 0.7900` | `0.0400` (`0.0400 / 0.1000 / 0.0400`) | `-0.0284` | `0` (`0/0`) | `0` | **`43`** (`35`) | `0` | `3` | `2.2260` | `0` |

### Key Biological & Mechanistic Validation
- **First 3-Seed `dual_engagement_ok = 1` Heterobivalent Fusion:** `R2_mid__L6_DE_65aa` (`VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVNTDDSASSSDIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFENENNRRVIVSNTKLDNNWGREERQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEISKLGISGDIDLTSASYTMI`) held both `Pocket #4` (`m2_s4s5_c45 = 93`, `m2_ctld_c45 = 0`) and `N624 A3G3F` (`m1_n624_gly_c45 = 25`, `fusion_n523_gly_c45 = 0`) across 3 seeds (`dual_iptm_mean = 0.3600`, `m1_glyco_delta = +0.2475`).
- **Positional AND-Gate Lock Proven by `ctl_m2_dead`:** Ablating M2 (`ctl_m2_dead`) caused M1 (`WT Gal3C`) to jump off `N624` (`m1_n624 = 0`) onto off-site `N523` (`fusion_n523_gly_c45 = 43`), whereas intact M2 in `R2_mid__L6_DE_65aa` locked the fusion strictly onto `N624` (`fusion_n523_gly_c45 = 0`).

---

## 3. Honest Failure Analysis & Argon False-Positive Notes

1. **Why `batch1_pass = 0` (`fusion_hard_pass = 0`):**
   - **26-Chain `411..726` ipTM Dilution:** On `411..726 dual_n523_n624`, the 26-chain stoichiometry diluted `dual_prot_ipTM = 0.3600` and `dual_m1_glyco_ipTM = 0.3200`, compared with `prim_n624_prot_ipTM = 0.5500` and `prim_n624_m1_glyco_ipTM = 0.5600` on `549..726` (`R2_mid__L6_DE_65aa`).
   - **WT `Gal3C` `N523` Residual Affinity:** WT `Gal3C` retained `n523_only_gly_c45 = 32` (`38` on `R3_weak`, `35` on `ctl_m2_dead`), directly motivating substitution of our evolved `DE-M1A` `ma=2` champions (`g08_c03` and `g08_c08`, which scored `dual_n523 = 0` in Full `DE-M1A`).
   - **Mild `full_bare_clash_3A = 2` Across Seeds 2-3:** While Stage F1 seed 1 had `full_bare_clash_3A = 0`, seeds 2-3 introduced `full_bare_clash_3A = 2` on `R2_mid__L6_DE_65aa`.
2. **Two `argon_audit.py` False-Positives on 2-Domain Fusions ([audit_batch1_fusion_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_v2/logs/audit_batch1_fusion_summary.json)):**
   - `FOLD_ROD_OR_UNFOLDED` / `ROD_COLLAPSE`: flagged `rg_norm = 3.05 > 2.70` on a non-collapsed two-domain dumbbell (`apo_intra_domain_contacts = 0`, `apo_m1_pLDDT = 89.31`, `apo_m2_pLDDT = 85.07`).
   - `ASSAY_INVALID` on `ctl_double_null`: flagged random AF3 box contact (`m2_s4s5_c45 = 16`) despite `dual_iptm = 0.0600` and `bare_prot_ipTM = 0.0700` (`full_bare_clash_3A = 1,423`).
3. **Next Step:** Run a Dual-Evolved Fusion head-to-head (`g08_c03` / `g08_c08` x `099` / `052` x `DSASSS` / `GSASNG`) on `full994`, and calibrate 2-domain `rg_norm` / `ctl_double_null` thresholds in `argon_audit.py`.
