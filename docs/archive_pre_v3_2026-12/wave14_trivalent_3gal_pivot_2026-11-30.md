# Wave 14 Red-Team Pivot: Trivalent 3-Gal Chelation (`Gal-L + Gal-M + Gal-N`) at Factor C `N624`

**Date:** `2026-11-29T17:01Z` (UTC) — PI-approved overnight autonomous pivot (`<= 08:30 AM CST`)
**Supersedes:** `wave13_rigid_dual_binder_strategy_2026-11-30.md` (proximal core-Fuc stem track **REJECTED ON DESK** per `W11-57`)

---

## 1. Ground-Truth MS Mandate (Multi-Site & Intra-`N624`)

Per verified LC-MS/MS (`MS_STANDARD.md` on `work`, Run 1 & Run 2 at `N624`):
- **At `N624` (mature `N599`):** `9.68%` `A3G3F` (`G3`, Run 1) / `0%` `A3G3F` (Run 2), competing against `66.6–71.2%` `G0`, `13.9–19.4%` `G1` (`A3G1F/A2G1F`), `6.8–7.1%` `A4G2F` (`G2`), and `2.6–2.7%` bare (`87.6–97.3%` core-Fuc, `0%` sialic acid).
- **At off-target Factor C sites (`MS_STANDARD.md` Run 1):**
  - **`N523` (mature `N498`):** **`24.95%` `A3G3F`** (`2.58x` higher `A3G3F` than `N624`!), `37.86%` `A3G0F`, `14.14%` `A2G0F`, `12.58%` `Gn`, `10.65%` `A1G0F`.
  - **`N767` (mature `N742`):** `0%` `A3G3F`, `13.32%` `A2G2F`, `10.92%` `A3G1F`, `14.28%` `A3G0F`.
  - **`N912` (mature `N887`):** `5.48%` `A3G3F`, `5.07%` `A4G3F`, `11.28%` `A2G2F`, `8.84%` `A3G2F`.
- **Twofold Selectivity Requirement:**
  1. **Intra-site glycoform specificity (`N624`):** Discriminate **`G3` (`A3G3F`)** from `G0` (`~70%`), `G1` (`~14–19%`), and `A4G2F` (`~7%`).
  2. **Site-context specificity (`N624` over `N523` & `N912`):** Because `N523` carries `24.95%` `A3G3F` and `N912` carries `5.48%` `A3G3F`, a carbohydrate-only `3-Gal` binder without `Sushi 4` site context / steric clearance **will** cross-react at `N523`/`N912`.

---

## 2. Adversarial Red-Team Disposition of Independent Colleague Advice

| Proposal from Colleague | Disposition | Exact Technical Rationale & Wave 14 Implementation |
| :--- | :--- | :--- |
| **Abandon proximal core-Fuc stem & monomeric single-Gal `1AFB` for Round 1** | **ACCEPTED** | Core-Fuc stem is shared by `87.6–97.3%` of `N624` competitors; monomeric single-Gal `1AFB` only rejects `G0` and gives at most `~3x` statistical avidity vs `G1`/`A4G2F`. Killed `work` `10 ns` `t4b_bb001_nat` / `1afb_native_2ca` & Colab `wave13-colab-1afb-monomer-af3.service`. |
| **Trivalent `3-Gal` chelation (`Gal-L + Gal-M + Gal-N`) for exponential `G3 >> G2/G1/G0` selectivity** | **ACCEPTED (with Sushi 4 Site Anchor)** | Engaging all 3 terminal `β1,4-Gal` residues is the cleanest thermodynamic separator of `A3G3F` (`G3`) vs `G0/G1/A4G2F`; **modified** to retain `Sushi 4` site-context anchor / steric compatibility so `N523` (`24.95% A3G3F`) and `N912` (`5.48% A3G3F`) are excluded on intact `994-aa` Factor C. |
| **Single-chain `3× ASGPR` fusion (`18` Cys / `9` disulfides)** | **REJECTED ON DESK** | Concatenating 3 native `ASGPR` CRDs into one polypeptide creates an `18-Cys` (`9` intradomain disulfide) kinetic folding-trap / scrambled-disulfide disaster in *E. coli* expression (`0 Cys` design rule for *de novo* linkers/scaffolds). **Replacement:** compact **`C3` homotrimer** of single-domain `ASGPR` (`<= 6` Cys per monomer, native fold) OR **Cys-free `Gal-3 C173S`** primary scaffold. |
| **Blind `Gal-3 C173S` / `β`-trefoil `3-Gal` docking before 3D geometry check** | **MODIFIED (Mandatory 3D Superposition Gate)** | `Gal-3 C173S` (`0` Cys!) is our **primary** monomeric Gal-binding module (`0.85` `AF3` verified), paired with compact `C3` trimeric/trivalent architectures (`Gal-3 C173S` trimer / `β`-trefoil / `de novo` cradle) **ONLY after passing a mandatory 3D rigid-body superposition gate** against MD-sampled `apo_glycan` (`gg` + `gt`) `(d_LM, d_LN, d_MN)` ensembles + intact `FullBare` clearance **BEFORE** any `RFdiffusion` or large `AF3` launch. |
| **Track 3 (`1AFB` `Ca2+`)** | **DEFERRED** | Monomeric `1AFB` cannot distinguish `G3` from `G1/A4G2F`; deferred unless a `C3`-symmetric trimeric `1AFB` geometry passes the 3D `3-Gal` superposition & `Sushi 4` clearance check. |
| **4-state counter-screen + MD `f_3Gal` metric** | **ENFORCED** | Every Wave 14 lead must pass 4-state `AF3` (`N624-A3G3F` vs `N624-A3G0F`, `N624-A3G1F`, `N624-A4G2F`) + intact `full994` (`N523`/`N912` off-site clearance) + explicit-solvent MD measuring **`f_3Gal`** (fraction of MD frames with all 3 Gal arms simultaneously engaged). Round 1 = **designs only** (zero extra wet-lab control mutants per PI override). |

---

## 3. Immediate Overnight Execution Plan (Phase 0 -> Phase 2)

1. **Dual-Basin `100 ns` `apo_glycan` MD (`Colab` Slot #1 `gg` `seed=101` + Slot #2 `gt` `seed=202`):** Extract joint `P(d_LM, d_LN, d_MN)` Gal-Gal distance distributions and `Sushi 4` / `FullBare` clash-free approach cones across both `Man(α1-6)` rotamer basins.
2. **3D Rigid-Body Superposition & `FullBare` Clearance Gate (CPU on `work`):** Screen candidate `C3` trimeric `Gal-3 C173S`, `ASGPR` `C3` trimer, `β`-trefoil (`3`-pocket), and `2+1` scaffolds directly onto MD medoids before any `RFdiffusion`/`AF3` compute.
3. **5-State Stage 2 Counter-Screen + `full994` + `f_3Gal` MD.**

---

## 4. Multi-Site MS Revision: Quadrivalent 4-Point AND-Gate (Step 1)

`MS_STANDARD.md` on `work` revealed that **`N523` (`N498`) carries `24.95% A3G3F`** (`2.58x` higher than `N624`'s `9.68%`) and **`N912` (`N887`) carries `5.48% A3G3F + 5.07% A4G3F` (`10.55%` G3)** (`N767` carries `0% A3G3F`). An unanchored 3-Gal glycan-only binder would bind ~79% to off-target `N523`/`N912`!

To achieve simultaneous **glycoform specificity (`G3` vs `G0/G1/A4G2F`)** AND **site specificity (`N624` vs `N523/N912`)**, Wave 14 targets a **Quadrivalent 4-Point AND-Gate**:
1. **`3x` Ultra-Weak Terminal-Gal Pockets (`Kd_gal ~ 200–500 uM`):** Attenuated `Gal-3 C173S` mutants or native `ASGPR H1` (`~500 uM`), keeping `N523-A3G3F` (and `N912` G3) weak (`~1 uM`, silent at `25–50 nM` working assay concentration).
2. **`+ 1x` Weak Polar `Sushi 4 [N624]` Site-Lock Foot (`Kd_prot ~ 200 uM – 1 mM`):** `150–350 Å²` polar BSA, `2–3` H-bonds/salt bridges, **ZERO hydrophobic hotspot**, delivering `20–100x` cooperativity strictly at `N624` (`~8–50 nM`) while rejecting `N523`, `N912`, `G0`, `G1`, and `A4G2F`.
3. **5-State Stage 2 Counter-Screen:** Expand the AF3/MD counter-screen from 4 states to **5 states**: `N624-A3G3F` (positive) vs `N624-A3G0F`, `N624-A3G1F`, `N624-A4G2F`, AND **`N523-A3G3F`** (plus intact `full994`).
