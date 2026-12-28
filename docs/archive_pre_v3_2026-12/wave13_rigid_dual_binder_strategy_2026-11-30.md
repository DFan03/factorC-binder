# Wave 13 Rigid Dual-Site Binder Strategy & Matched-Affinity Cooperativity Budget

> [!CAUTION]
> **RED-TEAM RETRACTION (`2026-11-29T16:42Z`, `W11-57`):**
> The **proximal core-Fuc stem track** (`Asn599/N624–GlcNAc1–α1,6-Fuc–GlcNAc2–Man3` collar / Track A2 proximal stem-first approach below) is **REJECTED ON DESK** against real `N624` LC-MS/MS data on Factor C:
> - **Core-Fuc stem sharing:** `87.59–97.31%` of ALL Factor C at `N624` carries the identical core-fucosylated stem (`A1G0F/A2G0F/A3G0F/A3G1F/A1G0M4F/M5F/A4G0F/A4G2F`).
> - **3rd-antenna `β1,4-GlcNAc` sharing:** `42–46%` of all Factor C (`~4.5x` more abundant than `A3G3F`) carries the 3rd-antenna `GlcNAc`.
> - **Actual competitor landscape (`0%` sialic acid in both runs):** `66.6–71.2%` `G0` (zero Gal), `13.9–19.4%` `G1` (1 Gal), `6.8–7.1%` `A4G2F` (2 Gal), vs `9.68%` `A3G3F` (`G3`) in Run 1 and `0%` `A3G3F` in Run 2 (`2.6–2.7%` bare).
> - **Verdict:** Any binder anchored primarily on the proximal core-Fuc stem or `3rd-antenna GlcNAc` is **DOA** (`88–97%` false-positive occupancy cross-reactivity). Round 1 designs MUST target the separating **multi-Gal `G3` (`Gal-L + Gal-M +/- Gal-N`)** chemistry and counter-screen against `A3G0F`, `A3G1F`, and `A4G2F`. See [`colleague_brief_glycoform_specificity_2026-11-30.txt`](file://<HOME>/protein-design/docs/colleague_brief_glycoform_specificity_2026-11-30.txt).

**Date:** `2026-11-30T00:30Z` (UTC)
**Scope:** Target `N624` (`P28175` mature `Asn599` `A3G3F` on Factor C `Sushi 4–5` [549..726])
**Architecture Verdict:** **Option (a) — Lock-Max-Glycan -> Grow-Foot -> 3-Tier Affinity Ladder**

> **PI Round-1 Override (2026-11-29T16:30Z):** *"controls are not needed for this round, don't waste time on it, we only test the designs first."*
> **NO control variants (no foot-knockout mutants, no extra control runs) in Round 1.** 100% of compute and wet-lab testing goes to actual candidate designs first (glycan-pocket designs + 3-tier `Sushi 4` ladder variants only). Control variants are deferred to a later mechanistic confirmation round.

---

## 1. Strategic Architecture (Lock-Max-Glycan -> Grow-Foot -> 3-Tier Affinity Ladder)

Do **not** optimize glycan binding and protein-foot affinity simultaneously from scratch, and do **not** zero out bare protein affinity as an artificial AF3 gate. Instead:

1. **Maximize and lock the glycan pocket first (`Kd_glycan ~ 5–50 uM` target)** against the true populated conformational ensemble of the glycan.
2. **Grow/tune the rigid `Sushi 4` protein foot second**, locking the glycan pocket and generating a **3-tier affinity ladder** (candidate designs only in Round 1; foot-knockout controls deferred per PI Round-1 Override).

---

## 2. Track A1: `1AFB` Monomerization & Single-Basin Rigid Docking

- **Neck Truncation & Interface Resurfacing:** Truncate the C3 N-terminal coiled-coil neck down to the core carbohydrate-recognition domain (`120–126 aa`) and resurface the inter-CRD trimerization patches.
- **Dual Oligomerization Gate (`2x` AND `3x`):** Verify **BOTH** `2x` homodimer AND `3x` homotrimer AF3 `ipTM < 0.25` (plus `ipSAE < 0.30`).
- **Ternary Active Site Integrity:** Retain the `Ca2+` coordination site and `cis-Pro`, and add secondary polar/packing contacts to the penultimate `GlcNAc` of `Gal-β1,4-GlcNAc` (`LacNAc`).
- **Single-Basin Branch Rule (`ω`-Invariance):** Dock on either the `α1,3-Man` arm (no exocyclic `ω` C5–C6 torsion) or a **single dominant `Man(α1-6)` MD Boltzmann basin** (`gg` or `gt`). **NEVER** strain one rigid protein backbone to simultaneously satisfy both `gg` and `gt` rotamers (`~7 kcal/mol` barrier / rotamer splitting).
- **Sushi 4 Loop Affinity Ladder:** Reshape the `Sushi 4` `[599–608]` contact loop into a `3–5` variant wet-lab affinity ladder rather than over-anchoring to sub-nanomolar bare protein affinity.

---

## 3. Track A2: Metal-Free Lead #1 / Track 4C Pocket Surgery FIRST

Do **NOT** grow a `Sushi 4` protein foot before rebuilding and validating the sugar pocket:

1. **Pocket Surgery First:**
   - Install `>= 2` parallel `Trp/Tyr` `CH–π` stacks on `α1,6-Fuc` (`C6`-methyl / `C3–C5` face) and `GlcNAc1/GlcNAc2`.
   - Build `5–8` bidentate/cooperative directional H-bonds with **`0` buried unsatisfied sugar `–OH` groups (`BUNS_gly_OH = 0`)**.
   - Extend pocket enclosure toward the 3rd-antenna branch point on the proximal `Asn599–GlcNAc1–Fuc–GlcNAc2–Man3` collar.
2. **Dynamic Retention Lock:** Verify pocket retention in **`100 ns` AMBER/GLYCAM explicit-solvent MD** BEFORE attaching any `Sushi 4` foot.
3. **Rigid Foot Growth & Ladder:**
   - Grow a `20–40 aa` rigid `Sushi 4` foot across **`3–5` MD-medoid conformations** (not a single static AF3 snapshot).
   - **Freeze the glycan pocket** and run a `LigandMPNN`/`SolubleMPNN` hydrophobic-bias ladder (`Tier 1`, `Tier 2`, `Tier 3`; omit foot-knockout control in Round 1 per PI Override).

---

## 4. Quantitative Matched-Affinity Cooperativity Budget

### Thermodynamic Model
$$
K_{d,\text{dual}} = \frac{K_{d,\text{prot}} \cdot K_{d,\text{glycan}}}{C_{\text{eff,net}}}, \qquad
\text{Selectivity}_{\text{vs bare}} = \frac{C_{\text{eff,net}}}{K_{d,\text{glycan}}}, \qquad
\text{Selectivity}_{\text{vs glycan}} = \frac{C_{\text{eff,net}}}{K_{d,\text{prot}}}
$$

- **Proximal Stem Advantage (`~15x` Higher Cooperativity):** Proximal `Asn599–GlcNAc1–Fuc–GlcNAc2–Man3` collar achieves **$C_{\text{eff,net}} \sim 150\text{ mM}$** vs **$C_{\text{eff,net}} \sim 10\text{ mM}$** at distal terminal `Gal` by bypassing `4–6` rotatable glycosidic torsions and the `~7 kcal/mol` `Man(α1-6)` `gg`/`gt` barrier.
- **Worked Target Example:** At $C_{\text{eff,net}} = 150\text{ mM}$, pairing $K_{d,\text{glycan}} = 20\ \mu\text{M}$ with $K_{d,\text{prot}} = 35\ \mu\text{M}$ yields:
  - $K_{d,\text{dual}} = 4.7\text{ nM}$
  - **$7,500\times$** selectivity over bare aglycone Factor C
  - **$4,300\times$** selectivity over free soluble glycan
- **Glycan Pocket Target:** $K_{d,\text{glycan}} \in [5, 50]\ \mu\text{M}$, `380–550 Å²` glycan BSA, `binder-glycan pair_iptm >= 0.70`, `0` buried unsatisfied sugar `–OH`s.

### Protein Foot 3-Tier Affinity Ladder (Round 1 = Designs Only)

| Tier | Foot BSA (`Å²`) | Polar % | Design / MPNN Bias | Role |
| :--- | :---: | :---: | :--- | :--- |
| **Tier 1 (Conservative)** | `250–350` | `65–75%` | `W/F/Y/I/L/M = -2.0` log-odds | Minimal bare-protein drift floor |
| **Tier 2 (Balanced Match)** | `350–450` | `50–65%` | `+1` aromatic/hydrophobic anchor; `W/F/I/L/M = -0.75 to -1.0` | Optimal `~10–50 uM` cooperative match |
| **Tier 3 (Aggressive)** | `450–550` | polar rim | `1–2` interior hydrophobic contacts (`0` bias at `2–3` interior pos) | Upper-bound capture rescue |
| *(Deferred Confirmation)* **Foot Knockout** | — | — | `2–3` Ala/Ser/repulsive mutations ablating `Sushi 4` foot | **SKIPPED in Round 1** per PI Override; optional later round for monovalent $K_{d,\text{glycan}}$ |

---

## 5. Scoring, Register-Preservation & Explicit-MD Pass Criteria

- **Monomer & Oligomer Safety:** `apo pTM > 0.85`; **`2x` homodimer AND `3x` homotrimer `ipTM < 0.25`**.
- **Holo Engagement:** `chain_iptm >= 0.70`, **`binder-glycan pair_iptm >= 0.70`**, `binder-protein pair_iptm ∈ [0.40, 0.70]`, `FullBare` clash `= 0` (`>= 4 Å` clearance).
- **Register-Preservation Gate (`<= 2.5–3.0 Å`, replacing bare-protein zeroing):** `bare ipTM ∈ [0.25, 0.55]` is **allowed** provided the bound `Sushi 4` register stays within `<= 2.5–3.0 Å` RMSD of the holo pose and remains weaker than holo (`Glyco > Bare`).
- **Off-Site Negative Design:** Explicit negative design and competition against `N498` (`P28175 N523` mature numbering).
- **Triplicate `100 ns` Explicit-Solvent MD:** Paired triplicate `100 ns` `holo` vs `glycan-deleted` explicit-solvent MD demonstrating a clear cooperativity stability gap plus favorable MM/GBSA / FEP `ddG`.
