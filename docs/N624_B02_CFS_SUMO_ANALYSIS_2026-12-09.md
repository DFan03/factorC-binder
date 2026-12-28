# `N624-B02` (`Bare-N624`) Wet-Lab `E. coli`-CFS Screen & `SUMO-His` Re-Expression Audit (`2026-12-09`)

**Status / Summary (`DONE_WITH_CONCERNS`, Scientist Verified):**
- **Experimental Update (`2026-12-09`):** In the CRO's initial `E. coli` cell-free synthesis (`E. coli`-CFS, `pCF1` vector) screen of the `16` delivered `N624-B02` constructs, only **`BB25-A`** and **`BB25-B`** (`2/16`) passed crude supernatant SDS-PAGE → anti-His Western blot. All constructs are being re-expressed with **`SUMO-His`**, while **`BB25-A`** and **`BB25-B`** advance to binding tests.
- **Key Findings:**
  1. `BB25-A` & `BB25-B` are the **ONLY `2/16`** `N624-B02` constructs combining **`MW ≥ 12.8 kDa` + native non-His N-term + full flexible `GGGSGGGSHHHHHH` C-tag**.
  2. Re-expressing all `16` with **uncleaved `N-SUMO-His`** will sterically/allosterically break **`8/16`** constructs unless **Ulp1-cleaved** (with strict tag-stripping hygiene to avoid double-His / dual-tag cloning errors).
  3. Testing `BB25-A/B` against **native glycosylated Factor C (~97.3% glycosylated at `N624`) alone** will cause a false-negative binding readout.

**Evidence Inspected:**
- [N624-B02_2026-11-24_metrics.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_metrics.tsv) & [N624-B02_2026-11-24_sequences_EN.xlsx](file://<DATA_ROOT>/protein-design/factorC-binder/ready_to_test/N624-B02_2026-11-24/N624-B02_2026-11-24_sequences_EN.xlsx) (`16/16` seqs verified `0` mismatch)
- [HISTAG_REPORT.md](file://<DATA_ROOT>/protein-design/factorC-binder/results/N624_histag_full/HISTAG_REPORT.md), [histag_decision_report.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/N624_histag_full/histag_decision_report.tsv), [constructs_scored.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/N624_histag_full/constructs_scored.tsv), [whole_enzyme_pse/summary.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/N624_histag_full/whole_enzyme_pse/summary.tsv)
- [N624_B02_his_tag_placement.tsv](file://<DATA_ROOT>/protein-design/factorC-binder/results/N624_big/picks/N624_B02_his_tag_placement.tsv), [HANDOFF.md](HANDOFF.md), `glyco_binders/runs/bare_s4s5_md/`

---

## 1. Crude `E. coli`-CFS Screen Mechanics & Why ONLY `BB25-A` / `BB25-B` Passed

### A. What the CRO's crude CFS SDS + WB report actually is
- Unlike live *E. coli* → IMAC → clean SDS → AKTA, high-throughput *E. coli* cell-free synthesis (`pCF1`, ~15–50 µL S30 extract) runs **unpurified soluble supernatant** directly on SDS-PAGE. The "very messy gel" is the endogenous *E. coli* S30 lysate proteome (ribosomal/chaperone/metabolic proteins + T7 RNAP) with no IMAC cleanup, so Coomassie only gives a rough supernatant band estimate.
- They run an **anti-His Western blot** to confirm a His-tagged band above S30 background. On standard Tris-Glycine SDS-PAGE + 0.45 µm nitrocellulose/PVDF electroblotting, **`<10–12 kDa` mini-binders are notorious false negatives** (diffuse bands near the dye front + membrane blow-through unless using 16% Tricine gels + 0.2 µm PVDF + short transfer/fixation).
- CROs default to **N-terminal `SUMO-His` (~12 kDa)** for two reasons: (i) standardizes 5′-UTR/translation initiation across every gene in CFS, and (ii) shifts `8–13 kDa` mini-proteins into the `20–25 kDa` SDS/WB sweet spot while aiding solubility.

### B. Verified Repo Pattern (`16` constructs, hard facts)
Cross-tabulating MW, N-terminal tag polarity, and C-tag architecture across all `16` shipped constructs reveals a sharp split:
1. **Passed (`2/2`): `BB25-A` & `BB25-B` are the ONLY two constructs in the entire 16-construct panel that simultaneously have:**
   - **MW ≥ 12.8 kDa** (`12.80` & `12.98 kDa`, `113 aa`),
   - **Non-His native-like N-terminus** (`MSILEELKEAA...` / `MSILEELKNAL...`), AND
   - **Standard flexible 8-aa `GGGSGGGS` spacer before C-His6** (`-GGGSGGGSHHHHHH`), plus SolubleMPNN cores with high monomer confidence (`mono pLDDT 92.14 / 91.42`, `0 Pro`, `pI 6.08 / 5.56`, `Q7.4 = -2.98 / -5.98`).
2. **All `7/7` N-His (`MHHHHHH...`) constructs failed (`0/7` passed):**
   - `BB01-A` (`13.23 kDa`, `MHHHHHHGSEEEKKKEEEKKK...`, legacy v1 ProteinMPNN, lowest primary mono `pLDDT 80.89`), `BB25-D` (`12.97 kDa`, `MHHHHHHGGGSGGGS...`, `pI 5.38, Q7.4=-7.95`), `BB27-A` (`11.86 kDa`, `MHHHHHHGGGSGGGS...`, lowest shipped mono `pLDDT 83.61`), `BB24-A` (`11.66 kDa`), and `BB23-A/B/C` (`8.90–9.14 kDa`, `79 aa`).
3. **All `4/4` small C-His constructs (`MW ≤ 10.2 kDa`) failed (`0/4` passed):**
   - `BB26-B` (`8.20 kDa, 74 aa`), `BB26-A` (`8.48 kDa, 74 aa`), `BB02-A` (`10.01 kDa, 99 aa`, most hydrophobic/low-charge core: `K+R=8, D+E=9, GRAVY -0.37`), `BB28-A` (`10.20 kDa, 87 aa`, most acidic: `pI 5.19, Q7.4=-9.89`).
4. **The 3 other C-His `BB25` siblings (`12.39–12.95 kDa`, same 98-aa backbone) ALL had Stage-4 non-standard C-tags (`0/3` passed):**
   - `BB25-C` (`12.39 kDa, 107 aa`, `66.3%` core id to `BB25-A`): truncated 2-aa `-GSHHHHHH` stub directly off C-term β-strand `IEKK` + more acidic (`pI 5.24, Q7.4=-7.98`) + `MSILDELKS...` (`D4`).
   - `BB25-E` (`12.95 kDa, 113 aa`, `67.3%` core id): non-standard `-GDGSIGGSHHHHHH` junction (`D` + hydrophobic `I`), lowest `BB25` complex `pLDDT 84.83`, yet nearly identical MW/pI/charge/N-term to `BB25-B` (`12.95 vs 12.98 kDa`, `pI 5.54 vs 5.56`, `Q7.4=-5.98`, `MSILEEIKK...`).
   - `RFD4-25A` (`12.72 kDa, 113 aa`, `46.9%` core id): unmodified pre-MPNN sequence with **`2 Pro` (`P51, P71`)**, lower surface charge (`K+R=13, D+E=20, GRAVY -0.63`), `MSVLTKLKE...`, and non-standard `-GKGYSGGHHHHHHH` (`His7` + aromatic `Y` junction).

### C. Ranked Biophysical Hypotheses (`n=16`, separated from verified facts)
1. **H1 (Highest likelihood for the 7 `<10.2 kDa` constructs — `BB26-A/B`, `BB23-A/B/C`, `BB02-A`, `BB28-A`):** **SDS-PAGE/WB low-MW detection false negative** (dye-front co-migration + PVDF/NC blow-through) compounded by `BB02-A` low-charge hydrophobicity (`GRAVY -0.37`) and `BB28-A` high acidity (`Q=-9.9`).
2. **H2 (Highest likelihood for the `0/7` N-His dropout — esp. `BB25-D`, `BB01-A`, `BB24-A`, `BB27-A`):** **N-terminal `MHHHHHH...` CFS translation initiation penalty** — consecutive `CAC/CAT` codons at positions 2–7 in `pCF1` frequently cause 5′-mRNA hairpins, local His-tRNA depletion/ribosomal drop-off in S30 extracts, or N-terminal cleavage/masking of His6 in crude lysate.
3. **H3 (Likely contributor on `BB25-C`, `BB25-E`, `RFD4-25A`):** **C-tag accessibility + core folding/mRNA variance** — `BB25-C`'s 2-aa `-GSHHHHHH` stub limits anti-His steric access; `RFD4-25A`'s 2 Prolines + lower SolubleMPNN polarity hurt CFS folding (`E. coli` S30 has low PPIase activity); **`BB25-E`'s failure despite matching `BB25-B`'s MW/pI/charge/N-term proves that unobservable DNA-level factors (vendor codon-specific 5′-mRNA hairpins in `pCF1`), C-junction `-GDGSIGGS` masking/degradation, or core solubility differences also matter.**
- *Quick diagnostic to request from CRO:* Did the 14 misses fail in **total CFS reaction** (translation failure / 5′-mRNA hairpin), **pellet vs supernatant** (aggregation), or **only on WB** (low-MW blow-through / masked His6)?

---

## 2. `SUMO-His` Re-Expression Risk Audit (All 16 Constructs, Both Scenarios)

*Note on tag orientation:* Standard `SUMO-His` is **N-terminal `His6-SUMO–[binder]`** (~12 kDa, ~30–35 Å globe; Ulp1 cleaves *after* SUMO's C-term `GG` → scarless native N-term). **C-terminal `binder–SUMO-His` does NOT fix N-terminal CFS initiation AND is NOT cleanly Ulp1-cleavable** (SUMO stays attached).

### Scenario 1: Uncleaved N-terminal `His6-SUMO–binder` used directly in binding assay (`6 SAFE`, `2 MODERATE`, `8 HIGH-RISK/BLOCKED`)

| Risk Tier | Construct | Shipped Tag | `N_pass` (AF3) | `N_s4_ipTM` / `RMSD` | `N_dInt` / `cone12` (nearest intact dom) | `C_pass` (`C_dInt`) | Practical Verdict (Uncleaved N-SUMO) |
|---|---|---|---:|---:|---:|---:|---|
| **SAFE (6)** | `BB23-A` | `N_his` | 1 | `0.77 / 1.21 Å` | `12.8 Å / 1.00` (`ASP577`) | 1 (`12.4 Å`) | **SAFE** (use ≥6–8 aa GS spacer after `GG`) |
| **SAFE** | `BB23-B` | `N_his` | 1 | `0.77 / 1.33 Å` | `12.4 Å / 1.00` (`GLY432`) | 1 (`12.7 Å`) | **SAFE** (keep GS spacer for T1 N-cap) |
| **SAFE** | `BB23-C` | `N_his` | 1 | `0.68 / 2.31 Å` | `10.2 Å / 1.00` (`GLY432`) | 1 (`12.1 Å`) | **SAFE** (keep GS spacer for T1 N-cap) |
| **SAFE** | `BB25-A` | `C_his` | 1 | `0.80 / 1.74 Å` | `12.3 Å / 1.00` (`PRO689`) | 1 (`12.8 Å`) | **SAFE** (`C_his` slightly better `0.85` & already works!) |
| **SAFE** | `BB25-D` | `N_his` | 1 | `0.50 / 0.97 Å` | `12.1 Å / 1.00` (`PRO689`) | 0 (`11.4 Å`, 35.6 Å flip) | **SAFE** (strictly N-only; C-term blocked) |
| **SAFE** | `BB27-A` | `N_his` | 1 | `0.71 / 0.59 Å` | `14.2 Å / 1.00` (`ASN572`) | 0 (`4.5 Å`, 31.8 Å flip) | **SAFE** (strictly N-only; C-term blocked) |
| **MOD (2)** | `BB02-A` | `C_his` | 0* | `0.81 / 1.05 Å` | `13.2 Å / 1.00` (`ASN572`) | 1 (`8.2 Å`, res82–84 `3.2 Å`) | **MODERATE/LIKELY OK** (`N_his` failed only minor `fold_proxies_ok=0`, `0` clash, `N_tag_min_dist=16.7 Å`; sterically safer at N than C) |
| **MOD** | `BB26-A` | `C_his` | 1 | `0.70 / 1.61 Å` | `11.2 Å / 1.00` (`GLU505`) | 1 (`11.7 Å`) | **MODERATE** (`N_tag_min_dist=4.12 Å` to CTLD; bulky 12 kDa SUMO needs long linker or Ulp1 cleavage) |
| **HIGH (8)** | `BB24-A` | `N_his` | 1 | `0.47 / 2.32 Å` | **`5.0 Å / 0.82` (`GLU505 CTLD`)** | 0 (`15.9 Å`, CTLD flip) | **HIGH-RISK / BLOCKED** (`res 1..3 = 3.6 Å` from CTLD; thin His6 squeezed out, 30 Å SUMO globe clashes!) |
| **HIGH** | `BB28-A` | `C_his` | 0 | `0.57 / 5.96 Å` | **`6.7 Å / 0.63` (`LYS688`)** | 1 (`13.1 Å`) | **HIGH-RISK / BLOCKED** (N-term buried `out_dot=0.24` + AF3 fail) |
| **HIGH** | `BB01-A` | `N_hlx12` | 0 | **`0.44 / 31.50 Å`** | **`8.7 Å / 0.94` (`LYS688`)** | 0 (`19.0 Å`, 31.2 Å flip) | **HIGH-RISK / BLOCKED** (flexible N-tag flipped `31.5 Å`; required rigid 12-aa `EEEKKKEEEKKK` helix) |
| **HIGH** | `RFD4-25A` | `C_junc2` | 0 | **`0.17 / 37.40 Å`** | `10.7 Å / 1.00` (`PRO689`) | 0 (`13.6 Å`, 37.0 Å flip) | **HIGH-RISK / BLOCKED** (`39` intact clashes, `37.4 Å` pose flip under `N_his`) |
| **HIGH** | `BB25-E` | `C_junc1` | 0 | **`0.20 / 29.82 Å`** | `12.1 Å / 1.00` (`PRO689`) | 0 (`11.8 Å`, 8.5 Å drift) | **HIGH-RISK / BLOCKED** (`29.8 Å` pose flip under `N_his`) |
| **HIGH** | `BB25-B` | `C_his` | 0 | `0.48 / 2.07 Å` | `11.2 Å / 1.00` (`PRO689`) | 1 (`11.9 Å`) | **HIGH-RISK** (`ipSAE 0.169→0.016` under `N_his`; C-His already passed CFS!) |
| **HIGH** | `BB25-C` | `C_short` | 0 | `0.44 / 1.92 Å` | `10.9 Å / 1.00` (`PRO689`) | 0 (`12.5 Å`) | **HIGH-RISK** (`ipSAE 0.143→0.044` under `N_his`) |
| **HIGH** | `BB26-B` | `C_his` | 0 | `0.61 / 0.44 Å` | `11.5 Å / 1.00` (`PRO689`) | 1 (`12.0 Å`) | **HIGH-RISK** (`ipTM 0.75→0.61, ipSAE 0.295→0.115` under `N_his`) |

*(C-SUMO-His check: only `BB25-A/B`, `BB26-A/B`, `BB28-A`, `BB23-A/B/C` are geometrically open at C-term; `BB27-A`, `BB02-A`, `BB24-A`, `BB25-D/C/E`, `BB01-A`, `RFD4-25A` all fail C-term AF3 or clash — plus C-SUMO fails to fix CFS initiation and cannot be Ulp1-cleaved.)*

### Scenario 2: Ulp1-Cleaved `His6-SUMO` (Recommended — Rescues ALL 16, Watch 2 Cloning Traps!)
1. **Trap 1 — Do NOT blindly fuse `His6-SUMO` onto our shipped Excel sequences (`N624-B02_2026-11-24_sequences_EN.xlsx`)!** Our shipped sequences **already include the His6 tags**:
   - Cloning raw Excel sequences downstream of `His6-SUMO` creates **double-His constructs (`His6-SUMO–MHHHHHHGGGSGGGS–core`)** on all **7 N-His constructs** (`BB01-A`, `BB23-A/B/C`, `BB24-A`, `BB25-D`, `BB27-A`) and dual-tagged (`His6-SUMO–M–core–His6`) on the **9 C-His constructs**.
2. **Trap 2 — Tag-retention vs reverse-IMAC incompatibility after Ulp1 cleavage:**
   - **Option A (Cleanest — Factor C immobilized in assay):** Strip our shipped N-His/C-His tags and artificial leading `M`, cloning the bare `parent_sequence` (`constructs_scored.tsv`) directly after SUMO's `GG`. Ulp1 cleavage + reverse Ni-NTA gives **100% scarless, tagless binders** (eliminates all 8 N-SUMO risks and restores untagged peak scores: `BB25-A 0.87`, `RFD4-25A 0.85`, `BB01-A 0.84`). *Requires binding assay that does NOT rely on anti-His capture of the binder.*
   - **Option B (If binding assay REQUIRES a His6 handle on the cleaved binder):** Keep the validated C-His tags on the 9 C-His constructs (strip leading `M` only), and for the 7 N-His constructs keep `HHHHHHGGGSGGGS–core` (or `HHHHHHGSEEEKKKEEEKKK–core` on `BB01-A`) after SUMO's `GG` (strip only `M` so Ulp1 leaves the AF3-validated N-His tag while bypassing `MHHHHHH` CFS initiation!). **Warning:** Because the cleaved binder still has `His6`, **reverse Ni-NTA will NOT remove cleaved `His6-SUMO`** — use SEC or `Strep-SUMO` if SUMO removal is needed.

---

## 3. `BB25-A` & `BB25-B` Binding Test Guidance & Critical Assay Traps

- **Head-to-Head Confidence (`BB25-A` is flagship; `BB25-B` is borderline):**
  - **`BB25-A`** (#1/16): `S4 ipTM 0.850`, `ipSAE 0.653`, `min iPAE 0.90 Å`, `pLDDT 91.79` (`mono 92.14, 0.59 Å`), `99.85% N624` buried (`arm2 99.83%, ipTM 0.61, 0 CTLD`), **`0` intact whole-enzyme clashes**, `6/6` `ReGlyco` blocked (`0.43`). *MD note:* `docs/HANDOFF.md` records a partial `33.8 ns` `bare_s4s5_md` checkpoint on `cloud` (paused `2026-12-03`); `glyco_binders/runs/bare_s4s5_md/bb25_a_50ns/` is empty locally on `<CONTROL_HOST>` (no completed MD metrics on disk).
  - **`BB25-B`** (#12/16, `74.5%` core id to `BB25-A`): `S4 ipTM 0.620`, `ipSAE 0.169`, `min iPAE 3.57 Å`, `pLDDT 86.89` (`mono 91.42, 0.57 Å`), `100.0% N624` buried (`arm2 98.28%, ipTM 0.38, 0 CTLD`), **`0` whole-enzyme clashes**, `6/6` `ReGlyco` blocked (`0.42`), no MD run. **Expect `BB25-A >> BB25-B`** (if `BB25-A` binds and `BB25-B` is weak/negative, that validates AF3 ranking rather than indicting the panel).
- **CRITICAL TRAP — Target Glycosylation at `N624`:**
  - Both `BB25-A` and `BB25-B` sit directly over `Asn624` (`99.85–100%` burial) and sterically clash with `6/6` N-glycans (`glycan_block_score 0.43 / 0.42`).
  - Per `MS_STANDARD.md`, native Factor C is **`97.3%` glycosylated at `N624` in Run 1 (`2.7%` bare)** and **`97.4%` glycosylated in Run 2 (`2.6%` bare)**.
  - **Testing ONLY against native glycosylated Factor C will produce a false negative or a tiny `≤3%` residual signal** from the `2.6–2.7%` bare subpopulation!
  - **Required Positive/Negative Assay Pair:**
    1. **Positive target (bare `N624`):** Unglycosylated **`E. coli`-expressed Sushi 4 (or Sushi 4–5)** or **sequon-knockout mammalian Factor C (`S/T626A`, keeping native neutral `Asn624` intact & unglycosylated)** — OR **PNGase F-deglycosylated Factor C** *(caveat: PNGase F deamidates `Asn624 → Asp624`, introducing a buried negative charge directly under the binder footprint that may modestly weaken affinity vs true `Asn624`)*.
    2. **Negative target (glycosylated `N624`):** **Native glycosylated Factor C** (`~97.3%` occupied) — near-zero binding vs strong binding on bare `N624` proves **both affinity AND bare-`N624` occupancy selectivity**!
    3. **Binder specificity control:** Include **`BB25-A-ctl`** (shipped interface-scrambled control, identical `C_his` tag & `12.87 kDa` MW) or empty-vector CFS control — especially critical if testing unpurified CFS supernatant rather than IMAC-purified protein.

---

## Update — Actual CFS Supernatant Yield Data (`2026-12-09`)

- **PI-Reported Supernatant Expression Estimates (`2026-12-09`):**
  - **`200–660 µg/mL` (`9` constructs):** `BB01-A` (`660 µg/mL`; `BB01-A-ctl`: `600 µg/mL`), `BB25-A` (`600 µg/mL`, WB PASS), `BB25-E` (`600 µg/mL`), `BB25-B` (`540 µg/mL`, WB PASS), `BB25-C` (`540 µg/mL`), `BB26-A` (`350 µg/mL`), `BB23-B` (`340 µg/mL`), `BB26-B` (`200 µg/mL`).
  - **Lower / Ambiguous:** `RFD4-25A` (`140 µg/mL`), `BB28-A` (`ambiguous`).
- **Key Revision (Earlier Hypothesis Falsified):**
  - Our earlier blanket "`MHHHHHH` blocks CFS translation" hypothesis is **falsified**: N-His constructs `BB01-A` (`660 µg/mL`), `BB01-A-ctl` (`600 µg/mL`), and `BB23-B` (`340 µg/mL`) expressed well, whereas `5/6` silent N-His constructs specifically share `MHHHHHHGGGSGGGS`.
  - High soluble yields (`200–660 µg/mL`) across `9` constructs prove the bottleneck is **Western blot detection / tag accessibility / `<10 kDa` blow-through / possible C-term-specific anti-His mAb or soluble aggregation**, NOT general expression failure.
- **Immediate Recommended Check (Before Re-Cloning All `16` into `SUMO-His`):**
  - Run a **1-step Ni-NTA micro-IMAC pull-down** on existing CFS supernatants of **`BB01-A`, `BB25-E`, `BB25-C`, `BB26-A`, `BB23-B`, `BB26-B`** (with `BB25-A` `+ctl` and no-DNA CFS `-ctl`) → **16% Tricine/Bis-Tris SDS-PAGE**.
  - Inspect the **raw WB image** (blank vs faint vs smear/aggregate) and confirm the **anti-His mAb clone** before re-cloning all `16` into `SUMO-His`.

---

## Final PI Decision & Action Plan (2026-12-09)

> **PI Decision (`2026-12-09`):** *"we ignore the WB result and go straight to IMAC and testing on the expressed ones on SDS, for future designs all with standard sumo-his which they know it works."*

1. **Ignore Anti-His WB as a Gate:** The WB result (`BB25-A`/`BB25-B` only, with all other lanes 100% blank despite `140–660 µg/mL` `Sup >> Ppt` SDS bands; `BB25-B` vs `BB25-E` twin proof; ACROBiosystems `PPM-M1001` ladder & universal `AY63`/`55F8` anti-His catalog check) is ignored as a gating filter.
2. **Immediate Wet-Lab Path (`9` SDS-Expressed Designs + Control):** Advance all `9` SDS-expressed `N624-B02` designs (`BB01-A`, `BB25-A`, `BB25-E`, `BB25-B`, `BB25-C`, `BB26-A`, `BB23-B`, `BB26-B`, `RFD4-25A`, plus `BB01-A-ctl`) straight to **IMAC purification → binding test** — testing against **bare/unglycosylated `N624`** (positive target, e.g., *E. coli* Sushi 4/4–5 or `S/T626A`) vs **native glycosylated Factor C** (`~97.3%` occupied at `N624`, negative control).
3. **Standard for All Future Designs (`SUMO-His`):** Standardize all future designs on **standard `SUMO-His`** (`His6-SUMO` at N-terminus):
   - Deliver **bare mature AA sequences** only (strip duplicate embedded `His6` and artificial leading `M`).
   - Enforce the **Ulp1 cleavage vs uncleaved N-term clearance gate** during computational design so every future construct is validated for standard `SUMO-His` expression/cleavage compatibility up front.
