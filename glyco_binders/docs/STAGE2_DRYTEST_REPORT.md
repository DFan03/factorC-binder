# Factor C N624 Stage-2 Glycosylated-Site Binder Dry-Test Report (`N624-G01` Mini-Cycle 1 Snapshot)

**Status & Recommendation (2026-11-24T12:23Z UTC): `REDESIGN` Hold (Independent Red-Team Verdict in [DRYTEST_REDTEAM_REVIEW.md](file://<HOME>/Desktop/protein-design/glyco_binders/docs/DRYTEST_REDTEAM_REVIEW.md)) — `0/59` strict Oracle-1 passers in the completed `Arm A (RFD4)` cohort (`40` BBs, `59` designs), while `A4G2F`-cradle conditioning + `Track S1 LigandMPNN` produced `3` glycan-dependent leads (`delta_ipTM = +0.26` to `+0.29`, `bare_ipTM = 0.07–0.17`, `o4_a3g0f_iptm` up to `0.6700`); DO NOT launch any `>= 500`-BB production run until the 5 mandatory pre-production fixes (`REC=3` relaxation, `Boltz-2`/`Chai-1` scoring, `Arm B RFD3` + fixed `Arm C` completion, and Mini-Cycle 2 rescue) pass.**

This `12:23Z` snapshot covers all `59` completed `Arm A (RFD4-Proteina v0.0.3)` designs (`18` unique backbones across `40` generated BBs, `40` bare `Sushi4` counter-screens, `16` Oracle-4 `{A1G0F, A3G0F, A4G2F, A3G0}` breadth + `ReGlyco` evaluations, and `12` `Boltz-2` covalent cross-oracle runs). In parallel on `work`, **`Arm B (RFD3)`** (`rc-foundry==0.2.0`: `2.69 GB` `rfd3_latest.ckpt` download plus `atomworks==2.2.0` / `biotite==1.6.0` / ligand `C1..N1` rescues) had generated `10/20` backbones and remained running (`0` scored rows in the `12:23Z` TSVs), and **`Arm C (BoltzGen v0.3.2)`** produced `1/5` selective dry-run hit (`bg_bb03_lmpnn1`: `glyco_ipTM = 0.39` vs `bare_ipTM = 0.12`, `delta_ipTM = +0.27`) before exiting nonzero on Mini-Cycle 1 ligand YAML constraints.

---

## 1. Arm, Sequence-Track & Target-Conditioning Comparison

All counts and medians below are read directly from [mc1_arm_summary.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/mc1_arm_summary.tsv) and [mc1_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/mc1_master.tsv). Across all `51` designed sequences (`26` `ligandmpnn` + `25` `hybrid_solmpnn`), `cys_cnt = 0`, `pro_cnt = 0`, and `sequon_cnt = 0` (`51/51` hygiene pass); `8` unmodified `rfd4_raw` sequences (`cys_cnt = 0`; `0–3` Pro, `0–3` sequons) are tracked separately.

| Arm | Sequence Track | Hotspot Mode | Designs (`n`) | Unique BBs | Bare Tested | Med `glyco_ipTM` | Max `glyco_ipTM` | Med `bare_ipTM` | Med `delta_ipTM` | Max `delta_ipTM` | `delta >= 0.25` | Med `glycan_hbonds_35` | Med `ch_pi` | Med `ΔRASA` (Å^2) | Med Unsat Polars | `ReGlyco` Pass Frac |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_rfd4` | `ligandmpnn` (`Track S1`) | `STEM_FUC` | 16 | 8 | 9 | 0.0700 | 0.4400 | 0.1600 | -0.0200 | **0.2900** | **2** | 0.0000 | 0.0000 | 104.6440 | 0.5000 | **0.8000** |
| `A_rfd4` | `ligandmpnn` (`Track S1`) | `STEM_NOFUC` | 10 | 5 | 8 | **0.1200** | **0.4600** | 0.1850 | -0.0450 | **0.2900** | **1** | 0.0000 | 0.0000 | 51.3796 | 0.0000 | 0.7500 |
| `A_rfd4` | `hybrid_solmpnn` (`Track S2`) | `STEM_FUC` | 16 | 8 | 11 | 0.0850 | 0.2900 | 0.2200 | -0.0800 | 0.1200 | 0 | 0.0000 | 0.0000 | 62.2360 | 1.0000 | 0.7500 |
| `A_rfd4` | `hybrid_solmpnn` (`Track S2`) | `STEM_NOFUC` | 9 | 5 | 7 | 0.0900 | 0.3400 | 0.2600 | -0.1000 | 0.0600 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| `A_rfd4` | `rfd4_raw` (`0-Cys` native) | `STEM_FUC` | 6 | 6 | 4 | 0.0750 | 0.2400 | 0.1750 | -0.1000 | 0.1100 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `A_rfd4` | `rfd4_raw` (`0-Cys` native) | `STEM_NOFUC` | 2 | 2 | 1 | 0.0800 | 0.1000 | 0.2300 | -0.1300 | -0.1300 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | N/A |
| `B_rfd3` | `rc-foundry==0.2.0` | `STEM_FUC` / `NOFUC` | 0* | 10/20* | 0* | N/A | N/A | N/A | N/A | N/A | 0* | N/A | N/A | N/A | N/A | N/A |
| `C_boltzgen` | `BoltzGen v0.3.2` | `A3G0F` probe | 0* | 0* | 0* | N/A | N/A | N/A | N/A | N/A | 0* | N/A | N/A | N/A | N/A | N/A |

*\*`Arm B (RFD3)` remained running on `work` (`10/20` backbones generated after `rfd3_latest.ckpt` download and dependency/ligand rescues; `0` scored rows in the `12:23Z` TSVs). `Arm C (BoltzGen)` produced `1/5` selective dry-run candidate (`bg_bb03_lmpnn1`: `glyco_ipTM = 0.39`, `bare_ipTM = 0.12`, `delta_ipTM = +0.27`) prior to exiting nonzero on MC1 ligand YAML constraints (`mc1_armC_boltzgen`, `20 s`).*

### Key Cohort Contrasts (`mc1_master.tsv`)
- **`Track S1 (LigandMPNN-Full)` vs `Track S2 (Hybrid Pocket + SolubleMPNN)` vs `rfd4_raw`:** Every design achieving `delta_ipTM >= 0.25` came from `Track S1 ligandmpnn` (`3/26`, `11.5%`, max `glyco_ipTM = 0.4600`, max `delta_ipTM = +0.2900`), compared with `0/25` in `Track S2 hybrid_solmpnn` (max `glyco_ipTM = 0.3400`, higher median `bare_ipTM = 0.2200–0.2600`) and `0/8` in `rfd4_raw` (max `glyco_ipTM = 0.2400`). Replacing exterior residues with `SolubleMPNN` in `Track S2` weakened glycan pose retention on `bb02` while elevating bare `Sushi4` background (`bare_ipTM` up to `0.4400` on `a_a4g2f_stem_nofuc_bb02_s2_1`).
- **`A4G2F`-Cradle Conditioning vs `A3G0F` Conditioning:** Conditioning on `A4G2F` (`39` designs, `11` unique backbones) yielded higher peak complex confidence (`max_glyco_ipTM = 0.4600`, `max_delta_ipTM = +0.2900`, `2` designs `>= 0.25`) than `A3G0F` (`20` designs, `7` backbones, `max_glyco_ipTM = 0.3300`, `max_delta_ipTM = +0.2600`, `1` design `>= 0.25`).
- **`STEM_FUC` vs `STEM_NOFUC`:** Both modes produced `delta_ipTM = +0.2900` leads (`2` in `STEM_FUC`, `1` in `STEM_NOFUC`), with `STEM_FUC` giving higher `ReGlyco` outer-arm pass fraction (`80.0%` vs `75.0%` in `Track S1`) and higher median `glycan_delta_rasa` (`104.64` vs `51.38 Å^2`).

---

## 2. Top Ranked Candidates & Multi-Glycoform Breadth (`mc1_master.tsv`, `o1/o2/reglyco_scores.tsv`)

All `51` `ligandmpnn`/`hybrid_solmpnn` designs verified `0 Cys / 0 Pro / 0 N-X-S/T`; `rfd4_raw` native rows are explicitly separated (`0–3 Pro / 0–3 sequons`). Notice that `ReGlyco` `reglyco_pass = 1` requires `reglyco_v2_frac17 <= 0.05` (non-clashing outer-arm sampling; raw details in [reglyco_scores.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/reglyco_scores.tsv)).

| Design ID | Track | Mode | Len | `C/P/Seq` | `stereo_ok` | `glyco_ipTM` | `bare_ipTM` | `delta_ipTM` | `ipSAE_gly` | `core_rmsd` (Å) | `nc45` (`sug`) | `hb_35` | `ch_pi` | `unsat` | `ΔRASA` (Å^2) | `rim_res` | `Boltz-2` `ipTM` | `O4` (`A1G0F / A3G0F / A4G2F / A3G0`) | `ReGlyco` `v2_f17` (`pass`) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`a_a4g2f_stem_nofuc_bb02_s1_1`** | `ligandmpnn` | `STEM_NOFUC` | 82 | `0/0/0` | 0 | **0.4600** | 0.1700 | **+0.2900** | **0.0600** | 25.3377 | 39 (7) | 3 | 0 | 7 | **494.26** | 10 | 0.8478 | `0.3700 / 0.6700 / 0.4600 / 0.5900` (`single_selective`) | `0.0774` (0) |
| **`a_a4g2f_stem_fuc_bb02_s1_2`** | `ligandmpnn` | `STEM_FUC` | 63 | `0/0/0` | 0 | **0.4400** | 0.1500 | **+0.2900** | 0.0587 | 15.0979 | 8 (4) | 4 | 0 | **0** | 121.58 | 11 | 0.7990 | `0.4100 / 0.5200 / 0.4400 / 0.5600` | `0.0176` (**1**) |
| **`a_a3g0f_stem_fuc_bb02_s1_1`** | `ligandmpnn` | `STEM_FUC` | 66 | `0/0/0` | 0 | 0.3300 | **0.0700** | **+0.2600** | 0.0426 | 25.2483 | 16 (4) | 1 | 0 | 4 | 237.17 | 10 | 0.8795 | `0.4600 / 0.3300 / 0.1100 / 0.1600` | `0.0990` (0) |
| `a_a4g2f_stem_nofuc_bb02_s1_2` | `ligandmpnn` | `STEM_NOFUC` | 82 | `0/0/0` | 0 | 0.2100 | 0.2000 | +0.0100 | 0.0000 | 17.7125 | 25 (9) | **8** | 0 | 1 | 445.64 | 11 | **0.9479** | `0.4700 / 0.3500 / 0.2100 / 0.5000` | `0.0173` (**1**) |
| `a_a4g2f_stem_fuc_bb02_s2_2` | `hybrid_solmpnn` | `STEM_FUC` | 63 | `0/0/0` | 0 | 0.2900 | 0.1700 | +0.1200 | 0.0459 | **14.1160** | 14 (4) | 0 | 0 | 2 | 175.03 | 13 | 0.6428 | `0.1100 / 0.5000 / 0.2900 / 0.0800` | `0.0425` (**1**) |
| `a_a4g2f_stem_nofuc_bb02_s2_1` | `hybrid_solmpnn` | `STEM_NOFUC` | 82 | `0/0/0` | 0 | 0.3400 | 0.4400 | -0.1000 | 0.0580 | 19.1683 | 27 (7) | 3 | 0 | 4 | 382.26 | 11 | N/A | **`0.6800`** `/ 0.2900 / 0.3400 / 0.4500` | `0.0327` (**1**) |
| `a_a3g0f_stem_nofuc_bb07_s1_1` *(Boltz-2 FP)* | `ligandmpnn` | `STEM_NOFUC` | 80 | `0/0/0` | 0 | 0.2000 | 0.1100 | +0.0900 | 0.0000 | 32.7708 | **0 (0)** | 0 | 0 | 0 | **0.00** | 12 | **0.9284** | `0.3200 / 0.2000 / 0.0700 / 0.1800` | `0.0092` (**1**) |
| **`a_a3g0f_stem_fuc_bb02_rfd4raw`** *(Pre-MPNN)* | `rfd4_raw` | `STEM_FUC` | 66 | `0/0/0` | 0 | 0.2400 | 0.1300 | +0.1100 | 0.0000 | 24.0084 | 27 (4) | 4 | 0 | 4 | 228.79 | 11 | 0.8641 | `0.4800 / 0.2400 / 0.1500 / 0.3200` | `0.1523` (0) |

- **Multi-Glycoform Breadth Highlights (`o4_*`):** In [mc1_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/mc1_master.tsv), `a_a4g2f_stem_nofuc_bb02_s1_1` jumps to `o4_a3g0f_iptm = 0.6700` and `o4_a3g0_iptm = 0.5900` (with `bare_ipTM = 0.1700`, `delta_o4_a3g0f = +0.5000`), showing transferable recognition of the `A3G0` / `A3G0F` core alongside `A4G2F` (`0.4600`); `a_a4g2f_stem_fuc_bb02_s1_2` likewise holds `0.4100–0.5600` across all `4` Oracle-4 glycoforms while passing `ReGlyco` (`reglyco_pass = 1`, `v2_frac17 = 0.0176`).

---

## 3. Root-Cause Diagnostics (`0/59` Strict Oracle-1 Passers)

1. **Universal `glyco_stereo_ok == 0` (`59/59`) from Raw AF3 `REC=3` N-Linkage Distortion:** Every single Oracle-1 AF3 complex failed `glyco_stereo_ok` (`0/59`), driven by distorted raw AF3 `REC=3` covalent N-glycosylation geometry (`ASN:CG–ND2–C1 = 150.7°–170.0°`, outside the `Sundar 2026` `110°–130°` gate, and compressed glycosidic `min_bond = 1.22–1.34 Å`, below the `1.35–1.55 Å` gate). Because `glyco_stereo_ok` is a hard Oracle-1 gate, no design could clear Oracle 1 even before pose or contact filtering.
2. **Zero `CH–π` Contacts (`ch_pi_contacts == 0` across `59/59`):** None of the `59` Arm-A designs formed an aromatic `Trp/Tyr/Phe` ring-centroid stack within `4.5 Å` of a pyranose ring (`0/59`), whereas `glycan_hbonds_35 >= 3` was reached by `6` designs (up to `8` H-bonds on `a_a4g2f_stem_nofuc_bb02_s1_2`) and `glycan_delta_rasa >= 120.0 Å^2` was cleared by `20` designs (up to `494.26 Å^2` on `a_a4g2f_stem_nofuc_bb02_s1_1`).
3. **Large AF3 Pose Drift (`glyco_core_rmsd = 4.69–62.27 Å`, `0/59 <= 2.5 Å`) & Broad `Sushi4` Rim Spread (`58/59` `> 4` Rim Residues):** `glyco_core_rmsd` exceeded the `2.5 Å` gate on all `59` predictions (minimum `4.6935 Å` on `a_a3g0f_stem_nofuc_bb07_s2_1`), and `58/59` contacted `5–21` `Sushi4` rim residues (`4` on `a_a4g2f_stem_nofuc_bb03_s1_2` only).
4. **`Boltz-2` Over-Confidence / False-Positive Trap (`12/12` `0.6423–0.9479` vs AF3 `0.17–0.46`):** Across the `12` tested designs, `Boltz-2` `cross_glyco_ipTM` spanned `0.6423–0.9479` (median `0.8476`) even when AF3 showed zero glycan contact (`a_a3g0f_stem_nofuc_bb07_s1_1`: `Boltz-2 = 0.9284` vs AF3 `glyco_ipTM = 0.2000`, `glycan_contacts_45 = 0`, `glycan_delta_rasa = 0.00 Å^2`, `glyco_core_rmsd = 32.77 Å`). `Boltz-2` cannot be used without strict `glycan_contacts_45`, `ΔRASA`, and `Chai-1` / AF3 contact verification.
5. **Unfinished `Arm B (RFD3)` & `Arm C (BoltzGen)` Constraint Exit:** `Arm B` required downloading `rfd3_latest.ckpt` (`2.69 GB`) and patching `atomworks==2.2.0` / `biotite==1.6.0` / ligand `C1..N1` indexing (`mc1_armB_rfd3`: `1985 s`, `10/20` backbones generated at `12:23Z`), while `Arm C` exited in `20 s` on Mini-Cycle 1 ligand YAML constraints despite yielding a `0.39` vs `0.12` (`+0.27`) dry-run selective hit (`bg_bb03_lmpnn1`).

---

## 4. Stage Wall Times (UTC) & Next Steps

All logged UTC timestamps from [timings.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/timings.tsv) (`5,668 s` total logged stage duration across preflight dry-run and Mini-Cycle 1):

| Stage | Start (UTC) | End (UTC) | Wall Time (s) |
|---|---|---|---:|
| `stageT0a_targets` (Dry-Run Target Build) | `2026-11-24T10:31:20Z` | `2026-11-24T10:31:38Z` | 18 |
| `stageT0b_arm_prep` (Dry-Run Arm Prep) | `2026-11-24T10:34:25Z` | `2026-11-24T10:34:45Z` | 20 |
| `stageD0a_gen` (Dry-Run Generation) | `2026-11-24T10:34:45Z` | `2026-11-24T10:38:59Z` | 254 |
| `stageD0b_mpnn` (Dry-Run MPNN) | `2026-11-24T10:38:59Z` | `2026-11-24T10:41:00Z` | 121 |
| `stageD0c_oracles` (Dry-Run Oracles) | `2026-11-24T10:41:00Z` | `2026-11-24T10:45:27Z` | 267 |
| `stageD0d_score` (Dry-Run Scoring) | `2026-11-24T10:45:27Z` | `2026-11-24T10:45:32Z` | 5 |
| `mc1_prep` (Run 1) | `2026-11-24T10:47:47Z` | `2026-11-24T10:47:59Z` | 12 |
| `mc1_armA_rfd4` (`40` BBs) | `2026-11-24T10:47:59Z` | `2026-11-24T11:02:17Z` | 858 |
| `mc1_armC_boltzgen` (Attempt 1) | `2026-11-24T11:02:17Z` | `2026-11-24T11:02:37Z` | 20 |
| `mc1_prep` (Run 2) | `2026-11-24T11:05:06Z` | `2026-11-24T11:05:15Z` | 9 |
| `mc1_armC_boltzgen` (Attempt 2) | `2026-11-24T11:05:15Z` | `2026-11-24T11:05:35Z` | 20 |
| `mc1_armAC_overlap_o1` | `2026-11-24T11:05:35Z` | `2026-11-24T11:21:01Z` | 926 |
| `mc1_armB_rfd3` (`10/20` BBs at `12:23Z`) | `2026-11-24T11:21:01Z` | `2026-11-24T11:54:06Z` | 1,985 |
| `mc1_seq_design` | `2026-11-24T11:54:06Z` | `2026-11-24T11:56:47Z` | 161 |
| `mc1_oracle1` (AF3 post-score) | `2026-11-24T11:56:47Z` | `2026-11-24T11:57:00Z` | 13 |
| `mc1_oracle2` (Bare `Sushi4` AF3, `40` designs) | `2026-11-24T11:57:00Z` | `2026-11-24T12:02:09Z` | 309 |
| `mc1_o34_reglyco` (`16` O4 + `ReGlyco` + `12` `Boltz-2`) | `2026-11-24T12:02:09Z` | `2026-11-24T12:13:19Z` | 670 |
| `mc1_report` | `2026-11-24T12:13:19Z` | `2026-11-24T12:13:19Z` | 0 |

### Proposed Next Steps (Pending User Approval Before Any Full Run)
1. **Fix `REC=3` N-Linkage Stereochemistry & `Arm B`/`Arm C` Completion First:** Inspect why raw AF3 `REC=3` outputs drift to `ASN:CG–ND2–C1 = 150.7°–170.0°` / `min_bond = 1.22–1.34 Å` (and evaluate `ReGlyco` / OpenMM constrained minimization before `glyco_stereo_ok` scoring), score the finished `Arm B (RFD3)` backbones once `20/20` complete on `work`, and fix the `Arm C (BoltzGen)` MC1 ligand YAML constraint failure.
2. **Mini-Cycle 2 Focused Optimization (`bb02`-Centered + `RFD3` Readout):** Run `Platinum` Mini-Cycle 2 prioritizing `A4G2F`-cradle `Track S1 LigandMPNN` + 2-round iterative `LigandMPNN <-> AF3` resampling (`Butcher 2025`) with aromatic `Trp/Tyr/Phe` pocket enrichment (fixing `ch_pi_contacts == 0`) and tighter `Sushi4` rim anchoring (`2–4` residues), alongside `Arm B (RFD3)` head-to-head comparison.
3. **Full-Scale Run Approval Gate:** Do **NOT** launch any full `320`-BB Stage-2 production run until Mini-Cycle 2 + `Arm B (RFD3)` finish and pass independent Red-Team review (`check_sequences`, `check_privacy`, stereochemistry audit) for explicit user approval.

---

## 5. Source Artifacts
- [N624_glyco_pipeline_plan.md](file://<HOME>/Desktop/protein-design/glyco_binders/docs/N624_glyco_pipeline_plan.md)
- [mc1_arm_summary.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/mc1_arm_summary.tsv) · [mc1_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/mc1_master.tsv) · [o1_scored.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/o1_scored.tsv) · [o2_bare_scored.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/o2_bare_scored.tsv) · [reglyco_scores.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/reglyco_scores.tsv) · [timings.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc1/timings.tsv)
- [n624_glyco_mc1.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_glyco_mc1.py)
