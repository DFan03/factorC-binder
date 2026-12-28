# Mini-Gal3 v2 Scientific Specification (`2026-12-01`)

**Status:** Approved Architecture Spec — Ready for `Coder` Implementation & Colab Pilot  
**Supersedes:** Wave 16 Track 16-A (`Mini-Gal3 v1`, `~78–85 aa`, `N174A`, `145–187` motif)  
**Canonical Numbering:** Factor C UniProt `P28175` (**`N624`** = mature `N599`; **`N523`** = mature `N498`); Human Gal-3C UniProt `P17931` (`1KJL` crystal numbering `113–250`).  
**Scope:** Standalone `A3G3F`-specific C3-homotrimeric mini-lectin (**ZERO `N523` counter-screens**; site-specificity at `N624` is solved separately by rigid linkage to the `Sushi 4` protein binder).

---

## 1. Root-Cause Diagnosis of Mini-Gal3 v1 Failures

Inspection of Mini-Gal3 v1 `.pse` models (`glyco_binders/scripts/run_wave16_denovo_gal3_mini_and_dual.py`) revealed four structural defects that v2 fixes directly:

1. **Missing `R144` & Intentional Pocket Weakening:** v1 cropped `1KJL` to `145–187` (`43 aa`), dropping `R144`, and applied `N174A` attenuation. Per PI `2026-12-01` directive, v2 restores **100% WT Gal-3C pocket chemistry** (`C173S` only for `0 Cys`) to maximize wet-lab N-glycan affinity.
2. **Under-Packed Backing Scaffold (`~78–85 aa`):** The `S3–S6` 4-strand β-sheet spans `~20 × 22 Å` and exposes 10 F-face hydrophobic sidechains (`I145, L147, F149, V155, F157, F159, F163, V170, I171, V172`). Growing only `35–42 aa` de novo forms at most 1–1.5 short helices, leaving an under-packed/hollow hydrophobic core.
3. **No Quantitative Core-Packing Gate:** v1 gated only on `apo pLDDT/pTM`, allowing thin/hollow β-sheet-plus-single-helix slabs to pass.
4. **Splayed Trimerization Tails & Unoptimized Coiled-Coil Interface:** Attaching an unverified coiled-coil stalk without a mandatory **Apo 3× Homotrimer AF3 gate** or heptad `a/d/e/g` optimization allowed splayed tails instead of a tight C3 helical bundle.

---

## 2. Frozen Motif & Immutable Chemistry Rules

- **Reference Structure:** `glyco_binders/inputs/wave14_lectins/1KJL.pdb` (Chain `A` Gal-3C + Chain `B` `GAL:2`, `12` heavy atoms including glycosidic `O1` exit vector; `0` metal, `0 cis-Pro`).
- **Frozen S3–S6 Motif (`144–187`, `44 aa`, `C173S` ONLY):**
  ```text
  RIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ
  ```
- **Intact WT Pocket Residues (10/10 FROZEN — ZERO intentional weakening):**
  `R144, H158, N160, R162, E165, N174, K176, W181, E184, R186` (NO `N174A`, `R144S`, `K176A`, or `R186S`).
- **Sequence Hygiene (HARD):**
  - `0 Cys` globally (`C173S` applied; cytoplasmic *E. coli* expression).
  - `0 Pro` in all de novo regions (native `P161` in frozen `FNPRF` β-turn is the sole native Pro waiver).
  - `0 N-X-S/T` sequons across the full sequence (re-scanned after every mutation/fusion).
  - `0 His-tag` at the design stage (expression tags decided only at wet-lab ordering).
- **Generator Policy (HARD):** **`RFD4-Proteina v0.0.3` ONLY** (PERMANENT `RFD3` BAN).

---

## 3. Monomer Core Architecture: 4-Strand β-Sheet + 2–3 α-Helix Backing Scaffold

Target monomer core length: **`105–135 aa`** (before attaching the C3 coiled-coil stalk), giving `61–91 aa` of de novo α-helical backing to fully cap the `S3–S6` F-face hydrophobic sheet.

### 3.1 `RFD4-Proteina v0.0.3` Conditioning & Recipes
Pin `1KJL 144–187` (`C_CRD CoordinateGroup=0`, `C_SEQ`, `C_IDX`) + `GAL` (`HETATM` Chain `G`, `12` heavy atoms incl. `O1`). Before GPU launch, EVERY annotated CIF MUST pass `check_annotated_cif.py` + `inspect_cif.py` (`0` forbidden codes) AND CPU `rfproteina.generate.get_dataset_from_cfg(cfg, 0)[0]`.

| Recipe ID | Topology (Monomer Core) | Total Core Length | Backing Design Goal | Pilot Rollouts |
|---|---|---|---|---|
| `v2_cterm_3h` | `S3–S6 (1..44)` + C-term `[64–88]` de novo | `108–132 aa` | 2–3 antiparallel α-helices capping `S3–S6` F-face; C-term exits apically away from `GAL` | `N = 64` |
| `v2_split_nc_3h` | N-term `[24–38]` + `S3–S6 (44 aa)` + C-term `[38–48]` | `106–130 aa` | N-term `H1` packs `S3/S4`, C-term `H2–H3` hairpin packs `S5/S6`; apical C-term exit | `N = 64` |

### 3.2 Sequence Design Protocol (`W11-28`, `W11-49`)
1. **Score `RFD4-Proteina` native co-designed sequences FIRST** (after verifying `0 Cys / 0 de novo Pro / 0 sequon` and intact `144–187` motif).
2. **Hybrid Re-Sequencing (`4` sequences/backbone passing BB+CB clash gate):**
   - Run **`LigandMPNN`** (`--ligand_mpnn_use_atom_context 1 --ligand_mpnn_use_side_chain_context 1`, `--omit_AA CP`) on de novo residues within `<= 10 Å` of `S3–S6` / `GAL` (locking all 44 `S3–S6` residues fixed).
   - Polish solvent-exposed de novo backing residues (`rASA >= 0.35`, `> 8 Å` from `S3–S6` / `GAL`) with **`SolubleMPNN`** (`--omit_AA CP`, locking motif + core interface) to prevent hydrophobic surface patches and non-specific monomer aggregation.

---

## 4. Quantitative Hydrophobic-Core Packing Gate (Stage 1 Pre-Filter)

Every monomer core MUST pass **ALL** computable packing and pre-organization gates (computed via Biopython Shrake-Rupley SASA `probe=1.4 Å`, DSSP, and Stage 1 Apo Monomer AF3) before coiled-coil attachment:

| Metric | Formula / Definition | Hard Gate | Purpose |
|---|---|---|---|
| `n_backing_helices` | Distinct de novo α-helices of length `>= 10 aa` | `>= 2` (target `2–3`) | Reject single-helix slabs |
| `designed_ss_frac` / `helix_frac_designed` | DSSP SS fraction / α-helix fraction in de novo region | `>= 0.65` / `>= 0.55` | Reject floppy loops |
| `rg_norm` | `Rg / (2.2 * L^0.38)` | `<= 2.35` | Compact globular fold; reject rods |
| `n_buried_hyd_core` | Count of `{V,I,L,M,F,Y,W}` with `rASA < 0.15` | `>= 14` | Reject thin/hollow cores |
| `hyd_core_frac` | Buried `{V,I,L,M,F,Y,W}` / all buried (`rASA < 0.15`) | `>= 0.25` | Enforce true apolar core |
| `sheet_to_helix_hyd_contacts` | Heavy-atom contacts (`<= 4.5 Å`) between `S3–S6` F-face hydrophobics (`I145,L147,F149,V155,F157,F159,F163,V170,I171,V172`) and de novo helices | `>= 18` | Proves backing helices actually pack onto β-sheet |
| `mean_cb_neighbors_core` | Mean `Cβ` neighbors within `8.0 Å` for buried core residues | `>= 11.0` | Rejects under-packed cavities |
| `exposed_hyd_patch_frac` | Fraction of surface (`rASA >= 0.35`) de novo residues in `{V,I,L,M,F,Y,W}` | `<= 0.12` | Prevents aggregation / non-specific dimerization |
| `exit_geometry` | `d(C_term_CA, GAL:C4)` & F-face outward dot product `cos(θ_exit)` | `>= 18.0 Å` & `>= 0.30` | Ensures CC stalk extends cleanly above sugar plane |
| **Apo Monomer AF3** (`>=2` seeds screen, `>=5` freeze) | `apo_pLDDT`, `designed_pLDDT`, `apo_pTM`, `motif_ca_rmsd`, `pocket_heavy_rmsd`, `pae_designed_to_motif` | `>= 85`, `>= 82`, `>= 0.80`, `<= 1.0 Å`, `<= 1.0 Å`, `<= 5.5 Å` | Pre-organized WT pocket + rigid backing scaffold |

*(Optional finalist diagnostic: Rosetta `packstat >= 0.58` and `cavity_vol <= 50 Å³`.)*

---

## 5. C3 Coiled-Coil Helical Bundle Anchor + Deterministic MCMC Interface Optimization

### 5.1 Stalk Attachment & Adapter Geometry
- **Coiled-Coil Seed Modules (`31–35 aa`, 4.5–5 heptads, `0 Cys / 0 Pro`):**
  - `CC-Tri-32`: `GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAA` (parallel C3 trimer)
  - `GCN4-pII-31`: `RMKQIEDKIEEILSKIYHIENEIARIKKLIG` (parallel C3 trimer)
- **Semi-Rigid Adapter Sweep (`4–8 aa`, `0 Cys / 0 Pro`):** Test 3 short adapters connecting the apical backing-helix C-terminus to the coiled-coil N-terminus: `GSAA` (4 aa, turn), `AEAAK` (5 aa, helical), `GSAAEA` (6 aa, semi-rigid), sizing the 3-pocket footprint to `14–28 Å` (matching `A3G3F` tri-antennary `~16–24 Å` reach without inter-head clashes).

### 5.2 Deterministic MCMC Sequence Optimization of Coiled-Coil `a/d/e/g` Positions
For each Stage-1-passing monomer core + adapter + initial C3 stalk (`CC-Tri` / `GCN4-pII`), run a **deterministic MCMC** (`200` steps, `T: 0.25 -> 0.03`, fixed RNG seed) to harden the trimeric coiled-coil interface while keeping the `Mini-Gal3` monomer core 100% frozen:

- **Mutable Positions (Coiled-Coil Only):**
  - **`a` positions (`i = 0 mod 7`):** Allowed `{I, V, L}` (prior favoring `I` for C3 trimer selectivity over dimers).
  - **`d` positions (`i = 3 mod 7`):** Allowed `{I, L, V}` (Harbury `I@a, I/L@d` trimer rule; optional single `N` buried-polar specificity gate banned at trimer `a` unless verified to keep C3 over C2).
  - **`e` and `g` positions (`i = 4, 6 mod 7`):** Allowed `{E, D, K, R, Q}` to maximize inter-helical `g_i <-> e'_{i+1}` salt-bridge ladders.
  - **`b, c, f` outer positions:** Fixed soluble/helical (`A, E, K, Q, R, S`; one `SolubleMPNN` pass if needed); **`0 Cys, 0 Pro, 0 sequon`** enforced at every proposal.
- **Composite MCMC Objective (`J_cc`):**
  $$J_{\text{cc}} = 1.0 \cdot \text{LL}_{\text{MPNN}}(\text{C3 bundle}) - 0.15 \cdot \Delta G_{\text{cc,inter}} + 0.50 \cdot N_{\text{eg\_saltbridges}} - 0.50 \cdot P_{\text{dimer\_bias}}$$
  where $\text{LL}_{\text{MPNN}}$ is ProteinMPNN log-likelihood evaluated on the C3 trimeric bundle template, $\Delta G_{\text{cc,inter}}$ is Rosetta/physics inter-chain coiled-coil binding energy (`fa_atr + fa_elec + hbond_sc + fa_sol`, clash-capped), $N_{\text{eg\_saltbridges}}$ counts complementary inter-chain `g_i -> e'_{i+1}` opposite-charge pairs (`<= 3.5 Å`), and $P_{\text{dimer\_bias}}$ penalizes dimer-favoring `L@a + V@d` motifs.
- **Advance Top-3 MCMC Variants** per monomer core to **Stage 2 (Apo 3× Homotrimer AF3)**.

---

## 6. Mandatory 4-Stage Validation & Glycoform Counter-Screen Pipeline (Colab `G4 -> A100 -> L4`)

All AF3 runs use official `alphafold3 3.0.1` (`--run_data_pipeline=false`, `N_MSA=1` for de novo regions + `pairedMsa=""`, `0 H100`).

### Stage 1 — Apo Monomer AF3 (`L ~ 105–135 aa`, Colab `L4`)
- **Pass Criteria:** All metrics in Section 4 (`apo_pLDDT >= 85`, `apo_pTM >= 0.80`, `motif_ca_rmsd <= 1.0 Å`, `n_backing_helices >= 2`, `n_buried_hyd_core >= 14`, `sheet_to_helix_hyd_contacts >= 18`, `mean_cb_neighbors_core >= 11.0`).
- **Diagnostic Only:** Bare monomer-core `2×` homodimer AF3 (`ipSAE / ipTM` recorded to ensure the backing helices themselves do not domain-swap prior to CC attachment).

### Stage 2 — Apo 3× Homotrimer AF3 (MANDATORY GATE, `L ~ 420–520 aa`, Colab `A100`/`L4`)
Directly eliminates splayed tails before spending holo complex compute:
- **Coiled-Coil Bundle Assembly:** All 3 inter-chain pairs `(A,B), (B,C), (C,A)` across the coiled-coil residue range satisfy **`cc_pair_iptm >= 0.65`** AND **`cc_min_pae <= 5.0 Å`**.
- **Zero Splayed Tails:** Coiled-coil α-helical fraction **`>= 0.85`** on all 3 chains; radial axis-to-helix `Cα` radius in **`[5.0, 7.2] Å`** across all heptads; **tip-to-base splay `<= 3.0 Å`**.
- **Coherent 3-Pocket Geometry:** All 3 `Mini-Gal3` heads intact (`motif_ca_rmsd <= 1.0 Å`, `0` inter-head heavy clashes `< 2.2 Å`); all 3 `W181` pocket normals point into the same hemisphere (`dot(n_pocket, n_C3_axis) >= 0.35`); pairwise pocket-to-pocket distances in **`[14.0, 28.0] Å`**.

### Stage 3 — Holo Glycoform-Only Counter-Screen AF3 (ZERO `N523`, Colab `A100`/`L4`)
Target: cut-scar-clean `sushi4_5_549_726_8ser` (`N624` = mature `N599`, explicit CCD + `bondedAtomPairs`, `glycan_chain_ids` restricted to sugars only per `W11-36`). **ZERO `N523` screens** (site-specificity is handled by the `Sushi 4` partner).

| State | MS Relevance at `N624` | Hard Pass Gate |
|---|---|---|
| **`N624-A3G3F` (Pos, 3 Gal)** | `9.68%` (Run 1) / `0%` (Run 2) | **`n_broken_glycan_bonds == 0`** (`<= 2.2 Å`, `W11-58`); **`n_gals_engaged == 3`** (`3/3` WT `W181` CH–π centroid `<= 4.8 Å` & tilt `<= 45°`, `>= 2` axial `Gal-O4` H-bonds `<= 3.2 Å` at `>= 95°` via `H158/N160/R162/N174/E184`, `0` buried OHs, `W11-59`/`W11-60`); **`core_fuc_c45 == 0`**, `core_cf_c45 <= 12`; **`chain_pair_iptm(trimer, A3G3F) >= 0.65`** (`W11-50`); CC bundle intact (`cc_pair_iptm >= 0.60`); `0` clashes vs `FullBareStericMap` (excluding `(549, 726)` crop, `W11-60`). |
| **`N624-A3G0F` (Decoy, 0 Gal)** | `66.6–71.2%` G0 | `n_broken_glycan_bonds == 0`; `n_gals_engaged == 0`; `core_fuc_c45 == 0`; `chain_pair_iptm(trimer, glycan) < 0.25`. |
| **`N624-A3G1F` (Decoy, 1 Gal)** | `13.9–19.4%` G1 | `n_broken_glycan_bonds == 0`; `n_gals_engaged <= 1`; `core_fuc_c45 == 0`. |
| **`N624-A4G2F` (Decoy, 2 Gal)** | `6.8–7.1%` G2 | `n_broken_glycan_bonds == 0`; `n_gals_engaged <= 2` (`3 vs 2` avidity gap adjudicated in Stage 4 MD via `f_3Gal`). |
| **`7A`-Ablated `-ctl` on `N624-A3G3F`** | Assay validity (`ASSAY_INVALID` gate) | `H158A/N160A/R162A/N174A/W181A/E184A/R186A` on all 3 chains -> `chain_pair_iptm(trimer, A3G3F) < 0.25`, `n_gals_engaged == 0`. |

### Stage 4 — Side-Chain-Visible PyMOL `.pse` + `50 ns` Explicit-Solvent MD (Colab `G4 -> A100 -> L4`)
1. **Side-Chain-Visible `.pse` Deliverables (synced to Mac):** Every finalist `.pse` MUST include two pre-saved PyMOL scenes with **full side-chain sticks + H-bond/salt-bridge dashes** (never ribbon-only):
   - **`Scene F1 (Glycan Pockets):`** Cartoon + full sticks for `R144, H158, N160, R162, N174, K176, W181, E184` on all 3 chains + SNFG-colored `A3G3F` sticks + H-bond dashes (`<= 3.2 Å`) + `W181` CH–π centroid dashes.
   - **`Scene F2 (Coiled-Coil & Backing Core):`** Cartoon + full sticks for coiled-coil `a/d` hydrophobic core (`I/L/V`), `e/g` inter-helical salt-bridge dashes (`<= 3.5 Å`), and `S3–S6`-to-backing-helix hydrophobic core sticks.
2. **`50 ns` Explicit-Solvent MD (`OpenMM >= 8.4` on `G4`/`A100`/`L4`, `AMBER ff14SB + GLYCAM06j-1 + OPC/TIP3P`, `150 mM NaCl`, `300 K`):**
   - Run `50 ns` holo `N624-A3G3F` + `50 ns` apo 3× homotrimer (and `50 ns` `N624-A4G2F` on top 3 finalists):
     - **`f_3Gal >= 0.85`** (fraction of frames with all 3 Gal locked in pockets),
     - **`cc_bundle_rmsd <= 2.0 Å`** (zero coiled-coil unraveling/splay),
     - **`monomer_core_rmsd <= 2.0 Å`** (backing helices stay packed on `S3–S6`),
     - **`n_broken_glycan_bonds == 0`** across 100% of frames.

---

## 7. Circuit-Breaker & Execution Summary

- **Dry Run First:** Generate `N = 8` backbones (`4` `v2_cterm_3h` + `4` `v2_split_nc_3h`) -> validate CIFs (`0` warnings) -> Stage 1 + MCMC + Stage 2 smoke test -> `argon_audit.py --check-round` before launching the `N = 128` pilot.
- **Stop / Escalation Triggers:** `0%` Stage 1 packing pass rate, `0%` Stage 2 C3 bundle pass rate, or `7A` `-ctl` `pair_iptm >= 0.25` (`ASSAY_INVALID`) halts scaling and routes back to `Scientist`.
