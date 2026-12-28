# Wave 10 Track A-v3B Wave-3 Diagnosis & M2 Champion Qualification (`2026-11-28`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Run:** `2026-11-28_n624_wave10_m2_v3b_wave3`
**Audits:** [audit_m2_v3b_wave3_primary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/logs/audit_m2_v3b_wave3_primary.json) (`ROUND_FAILED`, exit `2`) | [audit_m2_v3b_wave3_ctld.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/logs/audit_m2_v3b_wave3_ctld.json) (`ROUND_FAILED`, exit `2`) | [audit_m2_v3b_wave3_seq.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/logs/audit_m2_v3b_wave3_seq.json) (`ACCEPTED`, exit `0`)

---

## Executive Summary

**Wave-3 (`2026-11-28_n624_wave10_m2_v3b_wave3`, `68.5 min`) hit the Step-3 biophysical circuit breaker (`0/70` `primary_pass`, `0/2` `ctld_triage_pass`, Argon Gate B2 `ROUND_FAILED`), while cached 3-seed AF3 audit on `work` qualifies `v3b_s4s5_099_sa_s15_3_E55Q_R27Q` as a clean 32/32 hard-gate M2 Champion BB #1 (`glyco_ipSAE` 3-seed mean `0.3527 >= 0.35`). Fresh RFD4 M2 generation is paused immediately.**

---

## 1. Wave-3 Run Summary (`2026-11-28_n624_wave10_m2_v3b_wave3`)

Source files: [timings.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/timings.tsv), [m2_v3b_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/m2_v3b_report.json), [m2_v3b_shortlist.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/v3b/m2_v3b_shortlist.tsv), [m2_v3b_solmpnn.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/v3b/m2_v3b_solmpnn.tsv), [m2_v3b_primary_triage.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/v3b/m2_v3b_primary_triage.tsv), [m2_v3b_ctld_triage.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/v3b/m2_v3b_ctld_triage.tsv).

- **Wall Time (`UTC`):** `4,108 s` (`68.5 min`) from `2026-11-28T02:13:55Z` to `2026-11-28T03:22:23Z` (`stage_v3b_gen_mpnn = 3,221 s`, `stage_v3b_triage = 887 s`).
- **Pipeline Funnel:**
  1. **RFD4 All-Beta Generation:** `160` backbones generated (`V3B_S4S5`) -> `23` strict pass / `69` circuit-breaker pass (`max_anchor_bsa = 2,502.31 A^2`).
  2. **Shortlist & Hybrid MPNN:** `24` shortlisted backbones -> `70` unbiased hybrid MPNN sequences (`hygiene_000_ok = 1` on `70/70`; `13/24` BBs yielded `>= 1` sequence, `11/24` yielded `0`).
  3. **AF3 Primary Triage:** `0/70` `primary_pass` (top `primary_ipTM = 0.7600` on `v3b_s4s5_072_sol6`, `primary_ipSAE = 0.1295`).
  4. **AF3 CTLD-Comp Triage:** `0/2` `ctld_triage_pass` (top `ctld_comp_ipTM = 0.2900` on `v3b_s4s5_082_sol6`; `full_bare_clash_3A = 204` on `v3b_s4s5_082_sol6` and `58` on `v3b_s4s5_058_sol3`).
- **Argon Audits:**
  - `primary` Gate B2 ([audit_m2_v3b_wave3_primary.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/logs/audit_m2_v3b_wave3_primary.json)): `ROUND_FAILED` (`exit 2`, `0/70` non-control passers).
  - `ctld` Gate B2 ([audit_m2_v3b_wave3_ctld.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/logs/audit_m2_v3b_wave3_ctld.json)): `ROUND_FAILED` (`exit 2`, `0/2` non-control passers, severe `full_bare` clashes `204` and `58`).
  - Sequence hygiene ([audit_m2_v3b_wave3_seq.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/logs/audit_m2_v3b_wave3_seq.json)): `ACCEPTED` (`exit 0`, `0` issues across `70` sequences, `0 Cys / 0 Pro / 0 sequon`).

---

## 2. Root-Cause Diagnosis & Strategic Decision

1. **BB Sequon-Dropout Bug (`11/24` Zero-Sequence Shortlisted BBs):**
   In [m2_v3b_shortlist.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/v3b/m2_v3b_shortlist.tsv) vs [m2_v3b_solmpnn.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_wave3/v3b/m2_v3b_solmpnn.tsv), `11/24` (`45.8%`) shortlisted all-beta backbones produced `0` clean `0/0/0` sequences (and `2` BBs, `v3b_s4s5_059` and `v3b_s4s5_023`, produced only `1` sequence each). [n624_wave10_m2_v3b.py](file://<HOME>/protein-design/scripts/design/n624_wave10_m2_v3b.py#L124) and [L1776-L1803](file://<HOME>/protein-design/scripts/design/n624_wave10_m2_v3b.py#L1776-L1803) invoke SolubleMPNN and standard ProteinMPNN with `STANDARD_MPNN_BIAS_AA="C:-100,P:-100,A:-0.5"` without an `N:-2.5` sequon-rescue fallback pass.
2. **Low Zero-Shot Pocket #4 Hit Rate:**
   Observed zero-shot RFD4-all-beta Pocket #4 hit rate on sampled backbones is `~1-2%`.
3. **Decision:**
   **Pause fresh RFD4 M2 generation immediately.** If backup M2 diversity is needed later, patch the `N:-2.5` sequon-rescue fallback first and run MPNN plus triage only on the `11` already-generated zero-sequence Wave-3 backbones.

---

## 3. Cached 3-Seed `glyco_ipSAE` Qualification (Rescue Panel)

Local rescue metrics are grounded in [m2_v3b_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_summary.tsv) and [m2_v3b_rescue_report.json](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_rescue_report.json); 3-seed `glyco` `ipSAE_min` and `iface_pae` values for seeds 2 and 3 were verified directly from cached AF3 outputs on `work` by Neon.

### `v3b_s4s5_099_sa_s15_3_E55Q_R27Q` — Qualified M2 Champion BB #1 (32/32 Hard-Gate Pass)
- **3-Seed Glyco AF3:** `ipTM = 0.8800 / 0.8800 / 0.8800` (mean `0.8800`); `ipSAE_min = 0.3432 (s1), 0.3570 (s2), 0.3580 (s3)` -> **3-seed mean `0.3527 >= 0.35`**; `iface_pae = 5.1587 A` (`5.4877 / 4.8623 / 5.1262 A`); `0` clashes across `3/3` seeds (`full_bare_clash_3A_3seed_max = 0`, `a3g3f_glycan_clash_3A_3seed_max = 0`).
- **Primary & CTLD Gates:** `primary_ipTM = 0.8800`, `primary_ipSAE = 0.3637`; `ctld_comp_ipTM = 0.8500`, `ctld_comp_iface_pae = 6.5040 A <= 8.0 A`; `ctld_glyco_ipTM = 0.8400`, `ctld_glyco_iface_pae = 7.0458 A`.
- **ReGlyco, Apo & Geometry:** `ReGlyco = 0.9583 / 1.0000` (`N624 / N523`); `apo_pLDDT = 92.20`, `apo_ca_rmsd = 0.3115 A`; `d_term_n624_glycent = 26.5675 A` (`C`-term).
- **Root Cause of Prior Miss:** Missed `0.35` in [m2_v3b_summary.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_summary.tsv) (`glyco_ipSAE = 0.3432`) only because [n624_wave10_m2_v3b.py](file://<HOME>/protein-design/scripts/design/n624_wave10_m2_v3b.py#L2146) and [L2215](file://<HOME>/protein-design/scripts/design/n624_wave10_m2_v3b.py#L2215) discarded `s2/s3` `ipSAE`.

### `v3b_s4s5_052_sa_s10_1_K64A_S35G` — Provisional BB #2 (Retains `m2_anchor` Fail)
- **3-Seed Glyco AF3:** `ipTM = 0.7800 / 0.8300 / 0.8100` (mean `0.8067`); `ipSAE_min = 0.0865 / 0.1424 / 0.1210` (**3-seed mean `0.1166 < 0.35`**).
- **CTLD Gates:** `ctld_comp_ipTM = 0.7000`, `ctld_comp_iface_pae = 9.8879 A`; `ctld_glyco_ipTM = 0.5600`, `ctld_glyco_iface_pae = 14.8299 A`.
- **Disposition:** Reflects real AF3 glyco-pose softening; keep `m2_anchor` fail status and restrict to a provisional BB #2 trial ONLY in Full Batch-1 Fusion.

---

## 4. Ordered Continuation Plan for Next Session

1. Monitor, sync, and audit `DE-M1A` GPU dry-run (`2026-11-28_n624_wave10_de_m1a_dry`).
2. Patch [n624_wave10_m2_v3b.py](file://<HOME>/protein-design/scripts/design/n624_wave10_m2_v3b.py) (3-seed mean `glyco_ipSAE` + `N:-2.5` sequon-rescue), derive [m2_v3b_099_champion.tsv](file://<HOME>/protein-design/glyco_binders/results/wave10_m2_v3b_rescue/m2_v3b_099_champion.tsv), run `pytest`, run Argon `m2_anchor` audit, and run `sync_to_server.sh`.
3. Launch `Batch-1 Fusion` GPU dry-run (`MAX_PARENTS=1 MAX_LOOP_ITERS=2 DUAL_SEEDS=1 ENABLE_JUNCTION_DE=0` on `m2_v3b_099_champion.tsv`, `~20 min`), then sync and audit.
4. Launch Full `Batch-1 Fusion` (`MAX_PARENTS=2 DUAL_SEEDS=3 ENABLE_JUNCTION_DE=1`), followed by Full `DE-M1A` (`G=8 x P=12`).
