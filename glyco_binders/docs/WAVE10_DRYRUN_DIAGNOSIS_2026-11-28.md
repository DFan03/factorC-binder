# Wave 10 `DE-M1A` & `Batch-1 Fusion` Dry-Run Diagnosis (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`)
**Runs:** `2026-11-28_n624_wave10_de_m1a_dry` (`970 s` / `16.2 min`, `ROUND_FAILED` exit `2`) | `2026-11-28_n624_wave10_batch1_fusion_dry` (`328 s` / `5.5 min`, Stage F0c breaker exit `2`)

---

## Executive Summary

**Both Wave 10 GPU dry runs functioned properly as early circuit breakers before full production compute (`16.2 min` + `5.5 min`), exposing five concrete pipeline bugs (`DE-M1A` selectivity reward hack, shared `pairedMsa` cross-species Factor C pull on `DE-M1A` and `Batch-1 Fusion`, raw AF3 `glyco_stereo_ok == 0` false negative, `argon_audit.py` Gal3C-DE Pro waiver / control classification, and `R5_ctl` single-patch Pocket #4 ejection leaving backside `Sushi4` contact).**

---

## 1. `DE-M1A` Dry-Run (`2026-11-28_n624_wave10_de_m1a_dry`)

Source files: [de_m1a_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/de_m1a_summary.tsv), [de_m1a_promoted.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/de_m1a_promoted.tsv), [de_m1a_generations.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/de_m1a_generations.tsv), [de_m1a_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/de_m1a_report.json), [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/timings.tsv), [stage_de_m1a_gpu.log](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/logs/stage_de_m1a_gpu.log).

### Wall Time & Audit Status (`UTC`)
- **Timing:** `stage_de_m1a_gpu = 969 s` (`2026-11-28T03:57:37Z` to `2026-11-28T04:13:46Z`), `stage_report = 1 s` (`970 s` / `16.2 min` total).
- **Search Funnel:** `G=1, P=4, ELITES=2, GEN3_GATE_GEN=99` -> `6` total evaluated (`WT_masked`, `7A_ctl`, `g01_c01..c04`), `2` promoted (`g01_c04`, `g01_c02`), `4` final validated (`de_m1a_summary.tsv`), `0/4` `de_m1a_pass`.
- **Argon Round Audit ([audit_de_m1a_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry/logs/audit_de_m1a_round.json)):** `ROUND_FAILED` (`exit 2`, `3` issues: `PRO_VIOLATION` on `g01_c04` and `g01_c02`, `ROUND_FAILED_ZERO_PASS` under `profile=m1_pocket`).

### Summary Metrics (`de_m1a_summary.tsv`)

| `design_id` (`mutation_set`) | `is_ctl` | `a3g3f` (`s1/s2/s3` mean) | `man3` / `a2g2f` | `bare_S4` (`c45`) | `de_m1a_fitness` | `dual_m1` | `full994_glyco` / `prot` (`clash`) | `apo_pLDDT` (`rmsd`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `WT_LECTIN-Gal3C-DE_g01_c04` (`G70K,E73V`) | `0` | `0.7600` (`0.7967`) | `0.9300` / `0.7500` | `0.1300` (`52`) | `0.8036` | `0.0300` | `0.0300` / `0.2900` (`10`) | `91.95` (`0.2896 A`) |
| `WT_LECTIN-Gal3C-DE_g01_c02` (`L65D`) | `0` | `0.9200` (`0.8833`) | `0.9400` / `0.8600` | `0.1300` (`40`) | `0.3766` | `0.0300` | `0.0300` / `0.2700` (`21`) | `92.53` (`0.2426 A`) |
| `WT_LECTIN-Gal3C-C173S_WT_masked` (`WT`) | `0` | `0.9200` (`0.8933`) | `0.9400` / `0.8300` | `0.1100` (`36`) | `0.4116` | `0.0400` | `0.0300` / `0.2900` (`32`) | `92.47` (`0.2830 A`) |
| `WT_LECTIN-Gal3C-C173S-7A_ctl` (`7A`) | `1` | `0.0500` (`0.0633`) | `0.1800` / `0.0700` | `0.0900` (`41`) | `-9.9500` | `0.0300` | `0.0400` / `0.4900` (`8`) | `80.34` (`1.6183 A`) |

### Four Root Causes (`Argon` Audit)
1. **Selectivity Reward Hack (`n624_wave10_de_m1a.py` [L482-L492](file://<HOME>/protein-design/scripts/design/n624_wave10_de_m1a.py#L482-L492), [L693](file://<HOME>/protein-design/scripts/design/n624_wave10_de_m1a.py#L693)):** `run_sel` gated `S4 + Man3` and `S4 + A2G2F` on `a3_iptm >= 0.78`. `g01_c04` scored `a3g3f_glyco_ipTM = 0.7600 < 0.78`, so selectivity screens were skipped (`selectivity_evaluated = 0`), setting `man3_v = 0.0` and `a2g2f_v = 0.0` with zero penalty (`de_m1a_fitness = 0.8036`), beating `WT_masked` (`0.4116`). When post-validation ran `Man3 = 0.9300` and `A2G2F = 0.7500`, true fitness dropped to `0.1336` (`0.8036 - 0.6300 - 0.0400`).
2. **Spurious Cross-Species `pairedMsa` (`n624_wave10_de_m1a.py` [L346-L352](file://<HOME>/protein-design/scripts/design/n624_wave10_de_m1a.py#L346-L352)):** `build_de_m1a_masked_msa_fields` preserved `pairedMsa` (`13,487` rows across `613` species overlapping Factor C `full_bare_data.json` `50,000`-row `pairedMsa`), inducing artificial co-evolutionary protein-protein attraction on `dual_411_726` (`dual_m1_glyco_ipTM = 0.0300-0.0400`) and `full994` (`full994_glyco_ipTM = 0.0300-0.0400`, `full994_clash_3A = 8-32`, and `7A_ctl` `full994_prot_ipTM = 0.4900`).
3. **Unrelaxed AF3 v3.0.1 12-Sugar `glyco_stereo_ok == 0` False Negative (`af3_hall/structure.py:31,778,805,809-841`):** Every AF3 CIF including `WT_masked` failed `glyco_stereo_ok` (`0` across all rows), matching `stage_de_m1a_gpu.log` warnings on `Chain G NAG C1 <-> A:599 ND2` bond lengths (`2.814-3.750 A > 2.80 A` on raw unrelaxed AF3 output).
4. **Argon `PRO_VIOLATION` & Control Classification ([argon_audit.py](file://<HOME>/protein-design/agents/argon-reviewer/tools/argon_audit.py#L581-L583)):** `WT_LECTIN-Gal3C-DE_*` variants retain the exact `9` native Gal3C Pro residues (`exact_9_native_pro_ok = 1`) and `is_ctl = 0`, yet failed `_validate_wt_lectin_native_pro` because the waiver checked only intact `138-aa Gal3C-C173S` or locked `132-aa` core (`WT / R186S / 7A_ctl`).

---

## 2. `Batch-1 Fusion` Dry-Run #1 (`2026-11-28_n624_wave10_batch1_fusion_dry`)

Source files: [batch1_fusion_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/batch1_fusion_report.json), [f0_breaker.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/f0_ladder/f0_breaker.json), [m2_attenuation_ladder.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/f0_ladder/m2_attenuation_ladder.tsv), [selected_m2_anchors.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/f0_ladder/selected_m2_anchors.json), [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/timings.tsv), [stage_f0_select_and_af3.log](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/logs/stage_f0_select_and_af3.log), [audit_f0_m2_ladder.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry/logs/audit_f0_m2_ladder.json).

### Wall Time & Stage F0 Calibration (`UTC`)
- **Timing:** `328 s` (`5.5 min`) total (`2026-11-28T04:15:30Z` to `2026-11-28T04:20:58Z`): `stage_f0_prep = 2 s`, `stage_f0_scores = 231 s`, `stage_f0_select_and_af3 = 95 s`.
- **Stage F0 Calibration (`v3b_s4s5_099_sa_s15_3_E55Q_R27Q`):** `sign_calibration_ok = true` (`CAL_CORE_HOTSPOT = 0.0566`, `CAL_DISTAL_SURF = 0.044`, `n_fold_pass = 23`, `stab_tmol_spearman = 0.4724`); `audit_f0_m2_ladder.json` = `ACCEPTED` (`exit 0`, `issue_count = 0`).

### Attenuation Ladder Metrics (`m2_attenuation_ladder.tsv`)

| `ladder_rung` (`mutation_set`) | `stabddg_mean` | `thermompnn_ddg_fold` | `tmol_delta_dE_bind` | `bare_pose_ipTM` | `pose_ca_rmsd_to_r0` | `m2_sushi4` / `sushi5c` (`s4s5_c45`) | `pose_gate_ok` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `R0_WT` (`WT`) | `0.0000` | `0.0000` | `0.0000` | `0.8800` | `0.0000 A` | `40` / `48` (`88`) | `1` |
| `R1_mild` (`Q55N`) | `0.3606` | `0.3789` | `0.3520` | `0.8700` | `0.3882 A` | `40` / `48` (`88`) | `1` |
| `R2_mid` (`E9A,Q55N`) | `0.4329` | `0.3685` | `0.3711` | `0.8700` | `0.4834 A` | `43` / `47` (`90`) | `1` |
| `R3_weak` (`E9A,T39A`) | `0.4429` | `0.2961` | `2.3080` | `0.8600` | `0.2293 A` | `40` / `50` (`90`) | `1` |
| `R5_ctl` (`Q27A,D32A,F34Q,S35E,A36S,S37A`) | `n/a` | `n/a` | `n/a` | `0.4900` | `40.7892 A` | `60` / `0` (`60`) | `0` |

### Exact Halt Cause & Early Catch
1. **Stage F0c Breaker Halt (`n624_wave10_batch1_fusion.py` [L2090](file://<HOME>/protein-design/scripts/design/n624_wave10_batch1_fusion.py#L2090)):** `R0_WT` through `R3_weak` all passed `pose_gate_ok = 1` (`0.2293-0.4834 A` RMSD, `88-90` Pocket #4 contacts). `R5_ctl` mutated only `6` clustered residues (`27..37`), which successfully ejected M2 from Pocket #4 (`pose_ca_rmsd_to_r0 = 40.7892 A`, `m2_sushi5c_c45 = 0`), but left the remaining unmutated face able to form non-specific backside `Sushi4` contact (`bare_pose_ipTM = 0.4900 >= 0.35`, `m2_sushi4_c45 = 60` -> `pose_gate_ok = 0`), tripping `parents_passed_f0 = 0/1` (`exit 2`) before Stages F1–F3.
2. **Pre-Stage F1–F3 Catch (`n624_wave10_batch1_fusion.py` [L382-L392](file://<HOME>/protein-design/scripts/design/n624_wave10_batch1_fusion.py#L382-L392)):** `build_chimeric_fusion_msa_fields` contained the identical cross-species `pairedMsa` leakage (preserving `par_pad` instead of clearing `pairedMsa = ""`), caught before running fusion AF3 stages.

---

## 3. Planned Fixes Before Re-Running Both Dry Runs

1. **`n624_wave10_de_m1a.py`:** Clear `pairedMsa = ""` in `build_de_m1a_masked_msa_fields`; always evaluate selectivity (`Man3` / `A2G2F`) for every non-hard-rejected candidate (or penalize unevaluated selectivity conservatively) to eliminate the `0.78` cliff; relax or decouple raw unrelaxed AF3 glycosidic `C1-ND2` stereo check until post-relaxation.
2. **`argon_audit.py`:** Extend the `WT_LECTIN-Gal3C-DE_*` `9-Pro` native waiver for evolved Gal3C variants preserving the `9` native Pro positions (`exact_9_native_pro_ok == 1`) and `canonical_7_pocket_ok == 1`.
3. **`n624_wave10_batch1_fusion.py`:** Clear `pairedMsa = ""` in `build_chimeric_fusion_msa_fields`, and strengthen `R5_ctl` negative-control design (include Pocket #4 + Sushi4-interface multi-patch / polar-inversion knockout or verify `pose_rmsd` + `Sushi5c == 0` ablation) so `R5_ctl` cleanly zeroes `bare_pose_ipTM < 0.35` and `m2_s4s5_c45 == 0`.

---

## 4. Dry-Run #2 Addendum (`DE-M1A` Dry-Run #2 & `Batch-1 Fusion` Dry-Run #2)

### `DE-M1A` Dry-Run #2 (`2026-11-28_n624_wave10_de_m1a_dry2`)
Source files: [de_m1a_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry2/de_m1a_summary.tsv), [de_m1a_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry2/de_m1a_report.json), [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry2/timings.tsv), [audit_de_m1a_dry2_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry2/logs/audit_de_m1a_dry2_round.json).

- **Wall Time & Audit (`UTC`):** `752 s` (`12.5 min`, `2026-11-28T04:51:13Z` to `2026-11-28T05:03:45Z`). Argon round audit ([audit_de_m1a_dry2_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_de_m1a_dry2/logs/audit_de_m1a_dry2_round.json)) returned `ROUND_FAILED` (`exit 2`, `issue_count = 2`), with **`0` `PRO_VIOLATION`s** (`WHOLE_ENZYME_CLASH_MILD` on `g01_c02`, `ROUND_FAILED_ZERO_PASS`).
- **Effect of Fixes:** Clearing `pairedMsa = ""` restored `full994` N624 glycan engagement (`WT_masked`: `0 -> 42` contacts, `full994_glyco_ipTM = 0.3500`; `L65D` `g01_c02`: `0 -> 39` contacts, `full994_glyco_ipTM = 0.3400`; `7A_ctl`: `0` contacts, `full994_glyco_ipTM = 0.0300`, `full994_prot_ipTM = 0.2000`), and the selectivity reward hack was eliminated (`selectivity_evaluated = 1` on `WT_masked` and `g01_c02`).
- **Three Remaining Scoring Issues (`Argon` Audit):**
  1. [n624_wave10_m1_whole_enzyme_check.py](file://<HOME>/protein-design/scripts/design/n624_wave10_m1_whole_enzyme_check.py#L791-L792) did not exclude flexible loop `630..669` from rigid `full_bare` (`A:660..664` caused all `56` graft clashes on `WT_masked`).
  2. [n624_wave10_m1_whole_enzyme_check.py](file://<HOME>/protein-design/scripts/design/n624_wave10_m1_whole_enzyme_check.py#L798) used a `3.0 A` cutoff instead of `2.2 A` on native holo `full994`, flagging normal `~2.55 A` H-bonds as `11-18` clashes (`11` on `WT_masked`, `18` on `g01_c02`).
  3. Template-free masked `WT_masked` scores `full994_glyco_ipTM = 0.3500` (`< 0.45` gate).

### `Batch-1 Fusion` Dry-Run #2 (`2026-11-28_n624_wave10_batch1_fusion_dry2`)
Source files: [batch1_fusion_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry2/batch1_fusion_report.json), [m2_attenuation_ladder.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry2/f0_ladder/m2_attenuation_ladder.tsv), [closed_loop_trace.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry2/f1_linker/closed_loop_trace.tsv), [f1_breaker.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry2/f1_linker/f1_breaker.json).

- **Wall Time & Stage F0 PASS (`UTC`):** `585 s` (`9.8 min`, `2026-11-28T04:37:15Z` to `2026-11-28T04:47:00Z`). Stage F0 passed `1/1` (`R5_ctl` `bare_pose_ipTM = 0.1400 < 0.35`, `38.4822 A`, `pose_gate_ok = 1`, Argon `audit_f0_m2_ladder.json` = `ACCEPTED` exit `0`).
- **Stage F1 First `0`-Clash `prim_n624` Dual Engagement & Halt:** With `pairedMsa = ""`, Stage F1 achieved the first `0`-clash `prim_n624` dual engagement (`L6`: `37` contacts / `0.78`; `L8`: `42` contacts / `0.81`, `prot_ipTM = 0.61`, `0` external `full_bare` clashes), then halted at Stage F1 breaker (`exit 2`, `n_f1_pass = 0/1`) on `dual_n523_n624` because `ENABLE_JUNCTION_DE = 0` and `MAX_LOOP_ITERS = 2` left floppy `GGGS` linkers collapsed in apo (`apo_intra_domain_contacts = 78` on `L6`, `96` on `L8`; `L6` `full_bare_clash_3A = 55`; `L8` `N523` swing `34` / `clash = 92`). Triggered Dry-Run #3 with `ENABLE_JUNCTION_DE = 1` and `MAX_LOOP_ITERS = 4`.

---

## 5. `Batch-1 Fusion` Dry-Run #3 (`2026-11-28_n624_wave10_batch1_fusion_dry3`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/timings.tsv), [batch1_fusion_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/batch1_fusion_report.json), [f1_breaker.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/f1_linker/f1_breaker.json), [junction_de_trace.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/f1_linker/junction_de_trace.tsv), [f1_optimal_linkers.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/f1_linker/f1_optimal_linkers.tsv), [audit_f0_m2_ladder.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/logs/audit_f0_m2_ladder.json).

- **Wall Time & Stage F0 (`UTC`):** `1,879 s` (`31.3 min`) total (`2026-11-28T05:06:38Z` to `2026-11-28T05:37:57Z`): `stage_f0_prep = 1 s`, `stage_f0_scores = 234 s`, `stage_f0_select_and_af3 = 95 s`, `stage_f1_linker_loop = 1,549 s` (`ENABLE_JUNCTION_DE = 1, DE_GENS = 4, DE_POP = 6`). Stage F0 passed `1/1` ([audit_f0_m2_ladder.json](file://<HOME>/protein-design/glyco_binders/results/wave10_batch1_fusion_dry3/logs/audit_f0_m2_ladder.json) `ACCEPTED`, `exit 0`).
- **Stage F1 Junction DE Solved Apo Collapse & Achieved Simultaneous Dual Engagement (`dual_411_726`):** Across `24` Junction DE evaluations (`f1_breaker.json`), Junction DE eliminated apo collapse (`apo_intra_domain_contacts = 0-7`, `apo_noncollapse_ok = 1` on `18/24` variants) and achieved simultaneous `dual_411_726` `N624` + `Pocket #4` engagement with `0` off-site `N523` contacts:
  - `DEg3v2` (`GSNSGD`): `m2_sushi4_c45 = 42`, `m2_sushi5c_c45 = 47`, `m1_n624_gly_c45 = 33`, `fusion_n523_gly_c45 = 0`, `apo_intra_domain_contacts = 0` (`m1_glyco_ipTM = 0.3600`, `full_bare_clash_3A = 172`).
  - `DEg3v6` (`GSNSGG`): `m2_sushi4_c45 = 42`, `m2_sushi5c_c45 = 46`, `m1_n624_gly_c45 = 31`, `fusion_n523_gly_c45 = 0`, `apo_intra_domain_contacts = 0` (`m1_glyco_ipTM = 0.3700`, `full_bare_clash_3A = 293`).
  - `DEg4v1` (`GSASNG`): `m2_sushi4_c45 = 44`, `m2_sushi5c_c45 = 47`, `m1_n624_gly_c45 = 24`, `fusion_n523_gly_c45 = 0`, `apo_intra_domain_contacts = 7` (`m1_glyco_ipTM = 0.4000`, `full_bare_clash_3A = 298`).
- **Stage F1 Breaker Halt Root Cause (`CTLD` Truncation Hinges in `411..726`):** Truncated `411..726` lacks bracing from `1..410` and `727..994`, allowing `CTLD` in `dual_411_726` AF3 predictions to hinge `13.0-18.6 A` relative to `full_bare` (`DEg3v2`: `17.77 A`, `DEg3v6`: `13.02 A`, `DEg4v1`: `15.64 A`), brushing `Gal3C` (`holo_ctld_cl22 = 0-1`, `0` clashes vs `Nterm` / `LCCL` / `B-chain`, with only `CTLD_400_548` overlap against static `full_bare`).
- **Next Step:** Run a direct intact `full994` (`1..994` braced `CTLD`) probe on `DEg3v2`, `DEg3v6`, `DEg4v1`, and `L8` alongside matched controls.

---

## 6. Intact `full994` Fusion Probe Breakthrough (`DEg4v1` & `DEg3v6`)

Source files: [fusion_full994_probe_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_fusion_full994_probe/fusion_full994_probe_summary.tsv), [fusion_full994_probe_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_fusion_full994_probe/fusion_full994_probe_report.json), [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_fusion_full994_probe/timings.tsv), [audit_fusion_full994_probe_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_fusion_full994_probe/logs/audit_fusion_full994_probe_round.json).

- **Wall Time & Audit (`UTC`):** `1,756 s` (`29.3 min`, `2026-11-28T05:54:54Z` to `2026-11-28T06:24:10Z`). Argon `linked_fusion` round audit ([audit_fusion_full994_probe_round.json](file://<HOME>/protein-design/glyco_binders/results/wave10_fusion_full994_probe/logs/audit_fusion_full994_probe_round.json)) returned `ROUND_FAILED` (`exit 2`, `0` `PRO_VIOLATION`s, `BACKBONE_PSEUDOREPLICATION` + `ROUND_FAILED_ZERO_PASS` because `full994_dual` carried identical `A3G3F` at `N523` causing off-site competition).

### Intact `994-aa` Factor C Probe Metrics (`fusion_full994_probe_summary.tsv`)

| `probe_tag` (`linker_seq`, `is_ctl`) | `full994_n624` (`s4/s5c`, `m2_ctld`, `m1_n624`, `cl22`) | `n624` `prot / gly / overall` | `full994_dual` (`m2_ctld`, `n624/n523`, `cl22`, `n624/n523 ipTM`, `overall`) | `full994_bare` (`prot / m1_prot / overall`, `c45`, `cl22`) |
| --- | --- | --- | --- | --- |
| `DEg3v2` (`GSNSGD`, `0`) | `0/0`, `0`, `45`, `0` | `0.1800 / 0.5100 / 0.3500` | `19`, `0/69`, `0`, `0.0400/0.2100`, `0.2800` | `0.1700 / 0.1377 / 0.1700`, `35`, `0` |
| `DEg3v6` (`GSNSGG`, `0`) | `38/52`, `0`, `46`, `0` | `0.3300 / 0.4900 / 0.3900` | `8`, `0/63`, `2`, `0.0400/0.2000`, `0.2700` | `0.1500 / 0.1264 / 0.1500`, `44`, `0` |
| `DEg4v1` (`GSASNG`, `0`) | `37/52`, `0`, `43`, `0` | `0.4400 / 0.4800 / 0.4600` | `71`, `0/32`, `2`, `0.0400/0.2300`, `0.2700` | `0.1500 / 0.1284 / 0.1500`, `49`, `3` |
| `L8` (`GGGSGGGS`, `0`) | `0/0`, `13`, `35`, `2` | `0.1700 / 0.4400 / 0.3200` | `23`, `0/61`, `4`, `0.0400/0.2600`, `0.2700` | `0.1500 / 0.1282 / 0.1500`, `38`, `0` |
| `DEg3v2_7A_ctl` (`GSNSGD`, `1`) | `0/0`, `0`, `0`, `0` | `0.1400 / 0.0400 / 0.3500` | `18`, `0/0`, `0`, `0.0400/0.0900`, `0.2900` | `0.1400 / 0.1234 / 0.1400`, `42`, `1` |
| `DEg3v2_R5_ctl` (`GSNSGD`, `1`) | `0/0`, `0`, `33`, `1` | `0.2200 / 0.3800 / 0.3300` | `0`, `32/0`, `0`, `0.2600/0.0400`, `0.2700` | `0.1700 / 0.1365 / 0.1700`, `36`, `0` |

### Key Breakthrough & Mechanistic Findings
1. **First-Ever `0`-Clash Simultaneous Heterobivalent Engagement on Intact `994-aa` Factor C:** On `full994_n624`, BOTH **`DEg4v1`** (`GSASNG`: `n624_m2_sushi4_c45 = 37`, `s5c = 52`, `m2_ctld = 0`, `m1_n624 = 43`, `clash22 = 0`, `prot = 0.4400`, `gly = 0.4800`, `overall = 0.4600` vs `bare_overall = 0.1500` -> **`+0.31` cooperative AND-gate switch**) and **`DEg3v6`** (`GSNSGG`: `s4 = 38`, `s5c = 52`, `m2_ctld = 0`, `m1_n624 = 46`, `clash22 = 0`, `prot = 0.3300`, `gly = 0.4900`, `overall = 0.3900` vs `bare = 0.1500`) engaged `Pocket #4` and `N624 A3G3F` simultaneously with `0` clashes on the full proenzyme, while `7A_ctl` (`m1_n624 = 0`, `gly = 0.0400`) and `R5_ctl` (`s4/s5c = 0/0`) cleanly ablated their respective arms.
2. **Confirmation of Truncated `411..726` CTLD-Hinge Artifact:** Argon's `411..726` CIF audit confirmed `m2_ctld_c45 = 0` and `lnk_ctld_c45 = 0` on `DEg3v2`, `DEg3v6`, and `DEg4v1` (100% of `fusion_ctld_c45` was M1 brushing the hinged truncated CTLD). Upgrading Stage F1 from `fusion_ctld_c45 == 0` to `m2_ctld_c45 == 0` eliminates truncated-CTLD false-fails.
3. **`full994_dual` `N523` Competition Motivates Full `DE-M1A`:** When `N523` also carried identical `A3G3F` in `full994_dual`, un-evolved WT `Gal3C` shifted onto `N523` (`m1_n523_gly_c45 = 32-69`), confirming the value of Full `DE-M1A` (`G=8 x P=12`) to tune `M1` toward multi-antennary / `N624` context selectivity.



