# Factor C N624 Glycoform Assay: Differentiation Matrix, Kinetic Inference & Predictive Power Analysis

**Date:** 2026-12-02  
**Author:** Scientist (Platinum Advisory)  
**Target:** Horseshoe crab Factor C (UniProt `P28175`; canonical numbering `N624` = mature `N599`, `N523` = mature `N498`, `N767` = mature `N742`, `N912` = mature `N887`)  
**Ground-Truth Sources Verified on Disk:** `AGENTS.md` (MS_STANDARD summary), `docs/colleague_brief_glycoform_specificity_2026-11-30.txt`, `reference/structure/wang2002_factorC_notes.md`, `ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_metrics.tsv`, `results/wetlab_testable_panel_2026-12-02/WETLAB_ORDERING_SUMMARY_2026-12-02.md`, `glyco_binders/scripts/run_wave15_multivalent_s4lock.py`, `glyco_binders/docs/WAVE10_M2_RECOVERY_V3B_SPEC.md`.

---

## Executive Summary (Plain English)

1. **Critical Distinction Between Our Two Existing `N624` Protein Binders:**
   - **Stage-1 Bare-`N624` Binder (`N624-B02`: `BB25-A`, `RFD4-25A`, `BB02-A`, `BB23-A..C`):** Directly buries `Asn624` (`97–100%` burial) and is **sterically blocked (`6/6` `ReGlyco`) by ANY N-glycan** at `N624`. It measures **how much `N624` is unglycosylated (bare occupancy)** (`2.70%` in Run 1, `2.62%` in Run 2).
   - **`099_E55Q_R27Q` (`Sushi 4/5` `M2` Anchor):** Glycan-tolerant (`0` clashes against `N624-A3G3F`); un-attenuated it acts as a folded-`Sushi 4` total-protein control, and attenuated (`Kd ~ 200 µM–1 mM`) it serves as the Round-2 site-locking foot.
2. **Why Stage-1 Alone Cannot Separate `Run 1` from `Run 2`:** Total `N624` glycosylation occupancy is nearly identical across both batches (**`97.31%` vs. `97.39%`**; bare `2.70%` vs. `2.62%`). Instead, glycoform composition shifts across multiple classes simultaneously — including terminal galactosylation (A3G3F **9.68% -> 0.00%**, G1 **13.94% -> 19.38%**), hybrid mannose (A1G0M4F/M5F **17.11% -> 0.00%**), and afucosylated G0 (A1–3G0 **0.00% -> 9.80%**).
3. **What Adding Our Round-1 `3-Gal` Trimer (`Arm 2` / `Arm 4`) Solves — and Its Honest Blind Spot:**
   - Paired with `N624-B02` at **`20–100 nM`** + kinetic wash, the `3-Gal` trimer rules out under-occupancy, `G0` arrest (`66.6–71.2%`), `G1` (`13.9–19.4%`), `G2` (`6.8–7.1%` `A4G2F`, `~1–10 µM` fast/intermediate off), and core-Fuc cross-reactivity (`87.6–97.3%`).
   - **Honest Blind Spot (`N523` & `N912`):** Without Round-2 `Sushi 4` site-locking, a standalone `3-Gal` trimer can also bind `N523-A3G3F` (`24.95%`) and `N912-G3` (`10.55%`) unless bulky trimer geometry sterically clashes at `N523` (`425` clashes observed for `w14c` in intact `994-aa` AF3).

---

## 1. Quantitative Estimation Table (MS Ground Truth + Estimated Binder Behavior)

| Glycoform Class | `Run 1` `N624` | `Run 2` `N624` | Other Sites (`N523` / `N767` / `N912`) | Stage-1 Bare-`N624` (`N624-B02`) | `099_E55Q_R27Q` (`Sushi 4/5` Anchor) | Monomer `Mo` (`Arm 1/3`) Est. `Kd` & `k_off` | Standalone `Tri` (`Arm 2/4`) Est. `Kd` & `k_off` | Round-2 Site-Locked (`Sushi 4 + Tri`) `N624` vs `N523` |
|---|---|---|---|---|---|---|---|---|
| **Bare (Aglycosylated)** | `2.70%` | `2.62%` | `N523`: `0%` (`Gn 12.58%`) · `N767`: `0%` · `N912`: n.r. | **BINDS (`~1–50 nM`)** (Occupancy readout) | Binds (total `Sushi 4` control if WT; `~0.2–1 mM` if attenuated) | No binding (`> 10 mM`) | No binding (`> 10 mM`) | Silent at `25–50 nM` (`~0.2–1 mM`, `t_1/2 < 1 s`) |
| **`G0` (0-Gal, core-Fuc/Man)** | **`66.59%`** | **`71.23%`** | `N523`: `62.65%` (+`12.58% Gn`) · `N767`: `75.77%` · `N912`: `≥30.97%` | **Blocked (`6/6`)** | Binds (`0` clash with glycan) | No binding (`> 10 mM`) | No binding (`> 10 mM`, `0` core-Fuc) | Silent at `25–50 nM` (`N624` & `N523`) |
| **`G1` (1-Gal: `A3G1F`/`A2G1F`)** | `13.94%` | `19.38%` | `N523`: `0%` · `N767`: `10.92%` · `N912`: in `"etc."` | **Blocked (`6/6`)** | Binds (`0` clash) | `~50–200 µM` (`k_off ~10–100 s⁻¹`, `<0.1 s`) | `~20–70 µM` (1/3 pockets; `<0.1 s` wash-off) | Silent at `25–50 nM` (`~5–50 µM`) |
| **`G2` (2-Gal: `A4G2F`/`A2G2F`)** | `7.10%` | `6.78%` | `N523`: `0%` · `N767`: `13.32%` · `N912`: `≥20.12%` | **Blocked (`6/6`)** | Binds (`0` clash) | `~25–100 µM` (`k_off ~5–50 s⁻¹`) | **`~1–10 µM`** (2/3 chelate; `k_off ~0.1–2 s⁻¹`, `0.3–7 s`) | Weak/washes off (`~0.1–1 µM` at `N624`; silent at `25–50 nM`) |
| **`G3` (3-Gal: `A3G3F`/`A4G3F`)** | **`9.68%`** | **`0.00%`** | **`N523`: `24.95%`** · `N767`: `0%` · **`N912`: `10.55%`** | **Blocked (`6/6`)** | Binds (`0` clash) | `~20–70 µM` (`k_off ~3–30 s⁻¹`) | **`~5–50 nM`** (3/3 chelate; `k_off ~10⁻⁴–10⁻² s⁻¹`, `min–hr`) — hits `N624`, `N912` (+ `N523` unless clashed) | **`N624`: `~8–50 nM` (`min–hr`)** vs **`N523`/`N912`: `~1 µM+` / clashed (silent at `25–50 nM`)** |

---

## 2. What the 2-Channel Assay (`N624-B02` + Standalone `3-Gal` Trimer) Rules Out vs. Cannot Rule Out

- **Rules Out:** (1) Under-occupancy / aglycosylation at `N624`, (2) pure `G0` terminal-GlcNAc arrest (`66.6–71.2%`) & core-Fuc stem cross-reactivity (`87.6–97.3%`), and (3) `G1` (`13.9–19.4%`) / `G2` (`6.8–7.1%` `A4G2F`) false positives at `20–100 nM` + wash.
- **Cannot Rule Out Alone (Round 1):** If `N624` loses `A3G3F` (`9.68% -> 0%`) *independently* while `N523` (`24.95% A3G3F`) or `N912` (`10.55% G3`) stays high, a site-agnostic trimer can still read positive unless it sterically clashes at `N523`. Round-2 `Sushi 4` site-locking (`4-Point AND-Gate`) removes this confounder.

---

## 3. Inferring Binding Mode from Valency (`Mo` vs. `2-Gal` vs. `3-Gal`)

- **True `3-Point` Avidity (`1,000–10,000×` Jump):** `Tri` binds at **`~5–50 nM`** (slow `k_off`, `min–hr`) while matched `Mo` is silent at `50 nM` (`~50–200 µM`, `< 0.1 s` wash-off).
- **`2-Gal` Bivalent Ceiling:** `Tri` only reaches `~1–10 µM` (`10–100×` over `Mo`) with fast/intermediate wash-off (`seconds`).
- **Sticky / Non-Specific Artifact Catch:** If `Mo` itself binds `< 1 µM` (or binds `Run 2` / PNGase-F control), it immediately flags polypeptide or core-Fuc stickiness.
- **Assay Tip:** Keep Factor C immobilized at **low surface density** on SPR/BLI so one trimer cannot bridge two adjacent Factor C molecules.

---

## 4. Predictive Likelihood for Factor C N-Glycosylation-Dependent Activity

| Assay Tier | Predictive Likelihood | When It Works / Main Caveat |
|---|---|---|
| **Stage-1 Bare-`N624` Alone (`N624-B02`)** | **LOW (`< 20%`)** | Blind to `Run 1` vs `Run 2` (`2.70%` vs `2.62%` bare) despite `9.68% -> 0%` `A3G3F` collapse. |
| **Round-1 2-Channel (`N624-B02` + Standalone `3-Gal` Trimer)** | **MODERATE–HIGH (`~60–75%`)** if `G3` shifts globally across sites; **LOW–MODERATE (`~25–40%`)** if `N624` drops independently of `N523` | Strong batch-level galactosylation QC if `β1,4-GalT`/`GnT-IV` shifts across `N624/N523/N912` together (or if trimer sterically excludes `N523`). |
| **Round-2 2-Channel (`N624-B02` + `Sushi 4`-Locked `4-Pt AND-Gate`)** | **HIGH (`~75–85%`)** if enzymatic activity tracks `N624-A3G3F` (hypothesis; not yet proven) | Direct `N624-A3G3F` glycoform biomarker; only misses defects restricted solely to `N767` (`0% A3G3F`) or `N912` (cannot itself establish activity causality without paired functional data). |

**Immediate 1-Step Wet-Lab Check:** Test our Round-1 `Tri` vs. matched `Mo` (+ `N624-B02`) on **`Run 1` (`9.68% A3G3F`) vs. `Run 2` (`0% A3G3F`) Factor C** (plus PNGase-F control) at `20–100 nM`, optionally alongside LPS cleavage activity. **Data Grounding Note:** `Run 1` and `Run 2` are unlabeled MS glycoprofile snapshots with **zero enzymatic activity data on disk**, and multiple `N624` glycoforms shift simultaneously (`A3G3F 9.68% -> 0%`, hybrid `A1G0M4F/M5F 17.11% -> 0%`, afucosylated `A1–3G0 0% -> 9.80%`, `G1 13.94% -> 19.38%`). Comparing `Run 1` vs. `Run 2` therefore tests **glycoform-specificity** (`A3G3F`-positive vs. `A3G3F`-negative Factor C), **NOT** proven enzymatic-activity causality or "active vs. inactive lots." If `Run 1 >> Run 2` on `Tri` while `Mo` is silent, Round 1 already resolves the `A3G3F`-positive vs. `A3G3F`-negative MS snapshots; if `Run 1 ≈ Run 2` (both `>> PNGase-F`), it proves `N523`/`N912` masks `N624` and justifies Round-2 `Sushi 4` site-locking.
