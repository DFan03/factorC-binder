# Wave 10 `G01 Freeze Validation` Report (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_g01_freeze_val`
**Argon Audits (all `ACCEPTED`, exit `0`, `0` issues — "Cleared for G01 freeze!"):** [audit_g01_freeze_part1_3seed.json](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/logs/audit_g01_freeze_part1_3seed.json) | [audit_g01_freeze_his6_summary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/logs/audit_g01_freeze_his6_summary.json) | [audit_g01_freeze_part1_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/logs/audit_g01_freeze_part1_round.json)

---

**`wave10_g01_freeze_val` (`3,334 s` GPU / `55.6 min`, `2026-11-28T13:56:24Z`–`14:51:59Z` UTC) delivered `3/3` multi-seed (`2/3`-seed) intact `994-aa` `full994_pass = 1` confirmation across `099_R1_DEg4v1_WT` (`3s_mean = 0.3833 [min 0.3200]` vs `bare = 0.1833`, `Δ = +0.2000`), `099_R1_DEg4v1_c08` (`3s_mean = 0.3900 [min 0.3300]` vs `0.2033`, `Δ = +0.1867`, multi-seed evolved `ma=2` `g08_c08` lead), and `052_R2_DSASSS_WT` (`3s_mean = 0.4067 [min 0.3200]` vs `0.3333`, `Δ = +0.0733`, multi-seed BB #2 `052` lead), bringing the cumulative Argon-`ACCEPTED` `N624-G01` intact panel to `7` validated leads (`5` with `>= 2/3` seed confirmation across `099` and `052`) — cleared for G01 freeze.**

---

## 1. Runtime Breakdown (`UTC`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/timings.tsv), [g01_freeze_val_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/g01_freeze_val_report.json).

- **Wall time (`UTC`):** `3,334 s` GPU (`55.6 min`, `2026-11-28T13:56:24Z`–`14:51:58Z`) + `1 s` report (`14:51:59Z`; `3,335 s` total; `dry_check`: `0 s`).
- **Scope:** Part 1 (`3`-seed intact `full994_n624` vs `full994_bare` confirmation of `3` Wet-Lab Polish hits) + Part 2 (`14` neutral short C-terminal `His6` variants across `C_H6` `HHHHHH` and `C_GSGH6` `GSGHHHHHH`, `12` candidates + `2` double-null controls).

---

## 2. Part 1: `3/3` Multi-Seed (`>= 2/3`-Seed) Intact `full994` Confirmation

Source: [g01_freeze_part1_3seed.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/g01_freeze_part1_3seed.tsv).

| `short_tag` (`m2`, `m1`, `linker`) | `apo_c` (`hd`) | `s1` (`s4/s5c/ctld/n624/cl22`, `ov/bare`) | `s2` (`s4/s5c/ctld/n624/cl22`, `ov/bare`) | `s3` (`s4/s5c/ctld/n624/cl22`, `ov/bare`) | `3s_mean (min)` vs `bare` (`Δ_mean`) | `pass_cnt` |
| --- | --- | --- | --- | --- | --- | --- |
| **`099_R1_DEg4v1_WT`** (`099_R1`, `WT`, `GSASNG`) | `5` (`0.1100`) | `36/56/0/41/0`, `0.39/0.14` | `0/0/0/31/0`, `0.32/0.22` | `47/48/0/37/0`, `0.44/0.19` | **`0.3833 (0.3200)` vs `0.1833` (`+0.2000`)** | **`2/3`** |
| **`099_R1_DEg4v1_c08`** (`099_R1`, `g08_c08`, `GSASNG`) | `5` (`0.0700`) | `41/60/0/39/0`, `0.38/0.20` | `0/0/0/46/1`, `0.33/0.14` | `48/47/0/32/0`, `0.46/0.27` | **`0.3900 (0.3300)` vs `0.2033` (`+0.1867`)** | **`2/3`** |
| **`052_R2_DSASSS_WT`** (`052_R2`, `WT`, `DSASSS`) | `0` (`0.1000`) | `51/22/0/42/0`, `0.47/0.36` | `54/22/0/39/0`, `0.43/0.28` | `54/9/0/0/0`, `0.32/0.36` | **`0.4067 (0.3200)` vs `0.3333` (`+0.0733`)** | **`2/3`** |

- Combined with `wave10_final_full994_panel` (`099_R2_DEg4v1_WT` `3/3`, `099_R2_DEg3v6_WT` `2/3`, `052_R2_DSASSS_c03` `1/3`, `052_R0_DSASSS_c03` `1/3`), the cumulative Argon-`ACCEPTED` `N624-G01` intact library now comprises **`7` validated fusions (`5` with `>= 2/3` seed confirmation)** across both distinct M2 backbones (`099` and `052`) and both `WT_Gal3C` and evolved `ma=2` M1 (`g08_c03`, `g08_c08`).

---

## 3. Part 2: Neutral Short C-Terminal `His6` (`C_H6` & `C_GSGH6`)

Source: [g01_freeze_his6_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_g01_freeze_val/g01_freeze_his6_summary.tsv).

- **Zero tag-to-M2 brushing:** Across all `12/12` candidates (`6` `C_H6` `HHHHHH` and `6` `C_GSGH6` `GSGHHHHHH`), median tag-to-M2 contacts dropped to **`apo_tag_contacts_c45 = 0.0`** (`apo_tag_contacts_min = 0`), eliminating the `tag_c = 39–52` direct tag-to-M2 brushing seen on `N_His6`, `C_RigidHis6`, and `C_LEHis6`.
- **Apo M1/M2 brushing & Holo triage:** Unliganded 3-seed apo monomer contacts between M1 and M2 still ranged `apo_intra_median = 23–148` (`099`: `23–148`; `052`: `23–37`), and `0/8` Tier 2 holo evaluations passed (`0/6` candidates + `0/2` controls):
  - `099_R1_DEg4v1_c08_C_GSGH6` held `m1_n624 = 59`, `clash_22A = 0`, `ov = 0.3400 vs bare = 0.1800 (+0.1600)` with M2 unlocked (`0/0/0`).
  - `052_R2_DSASSS_c03_C_GSGH6` (`49/23/0/33`, `cl22 = 1`, `ov = 0.4600 vs 0.3800`) and `052_R2_DSASSS_WT_C_GSGH6` (`50/23/0/37`, `cl22 = 2`, `ov = 0.4600 vs 0.4000`) retained Pocket #4 + N624 engagement with `1–2` mild `2.2 A` contacts.
  - Controls `ctl_099_double_null_C_H6` (`0/0/5/0/0`, `gly = 0.0400`) and `ctl_052_double_null_C_H6` (`0/0/17/0/0`, `gly = 0.0500`) cleanly ablated.
- **Wet-lab recommendation:** Deliver **untagged / protease-cleavable** (`7` intact leads) alongside **`099_R2_DEg4v1_WT` + C-terminal `GSGHHHHHH`** (which passed holo cleanly with `0` clashes at `38/56/0/39/0`, `ov = 0.4000`, `gly = 0.4800` in [final_full994_panel_his6.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_final_full994_panel/final_full994_panel_his6.tsv)) as the primary tagged expressible construct.
