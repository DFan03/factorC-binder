# Wave 10 Engineering Execution Brief: Heterobivalent ("AND-Gate") Glycoform-Specific N624 Binders

**Handover Target:** `Claude Code (Sonnet 5.5)` | **Timestamp (UTC):** `2026-11-26T04:55Z` | **Campaign:** `N624-G01` (Factor C UniProt `P28175`, Stage 2)
**Status Guard:** Stage-1 `N624-B02` ([ready_to_test/N624-B02_2026-11-24/](file://<HOME>/Desktop/protein-design/ready_to_test/N624-B02_2026-11-24/)) is **FROZEN & UNTOUCHED**. Zero `<USER>` GPU jobs are running on `work`.

---

## 1. Status & Pivot Summary (`2026-11-26T04:55Z UTC`)

- **Why Stage 2 Pivoted After Waves 6–9:**
  - Wave 9 single-site `arm2 + A3G3F` champions (`H1_7A_S92Q` `0.7000 ± 0.000`, `Δ = +0.5900`, `ipSAE3 = 0.2573`, `SC = 0.6825`; `H1_7A_S86Q` `0.6767`, `N767 = 0.0400`, `His6 PASS`) performed strongly against `N624+A3G3F` alone.
  - However, intact `arm2` **dual-glycan competition** (`N523+A3G3F` at pos `88` chains `C..N` + `N624+A3G3F` at pos `189` chains `O..Z`, [wave9_dual_n523_n624_competition.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/wave9_rational_n523_counter/wave9_dual_n523_n624_competition.tsv)) failed **`0/15` seeds** (`dual_ipTM = 0.050–0.080`, **`0.00` `N624` contacts**, `16.0–25.3` `N523` contacts) -> honest Stage-2 **`NO-GO`** on single-domain Wave 9.
- **Approved Wave 10 Architecture (Monomeric Heterobivalent "AND-Gate"):**
  `[Module 1: Glycoform-specific binder] – [6–10 aa directed linker] – [Module 2: Top-down attenuated Sushi4 anchor]`
- **Core Assay Complementarity:** Stage-1 `N624-B02` already measures **total glycan occupancy** (binds bare `N624`, blocked `96/96` by ReGlyco). Stage-2 Wave 10 separates **glycoform identity at `N624`** via avidity: neither weak micromolar module holds alone (`t_1/2 < 0.35 s` bare washout), while **co-engagement** (`Module 1` on `N624` glycan branch + `Module 2` on CTLD-distal `Sushi4` patch) yields nanomolar capture.

---

## 2. Locked User Decisions (`2026-11-26`)

1. **Glycoform Specificity Balance (`Option 1A + Option 1B` Head-to-Head Dry Run):**
   - `Proteina-Complexa` (`Didi et al., bioRxiv:10.64898/2026.09.12.751118` / `PMC13596280`, Sep 2026; companion to `arXiv:2603.27950`, Type II A pentasaccharide `<10 kDa`) hit `15/23` FP, `10.1–814.3 µM` across FP (`designs 3, 4, 9, 22`; `Design 3` extrapolated) and BLI (`design 15`), `6/23` RBC agglutination, and `1/23` (`Design 3`, `~4%`) single-group specificity (Type A2 vs Type B).
   - Test **BOTH** targets in Phase 1 Dry Run with Hot-JAX `AF3` multi-state counter-scoring:
     - **Option 1A (`Gal-β1,4-GlcNAc-β1,2-Man`, 3-sugar `LacNAc-Man`, `~42` heavy atoms):** Separates galactosylated complex glycans (`FA3G3` / `FA2G2` / `FM5A1G1`) from agalactosyl `FA1` / `FA2` & `M5–M8`, gains `3×` statistical antenna preference on `FA3G3`, and is hedged by `Human Gal-3C C173S`. Counter-score **`[+target (LacNAc-Man), -GlcNAc-Man, -Man3]`**.
     - **Option 1B (`Gal-GlcNAc-β1,4-[Gal-GlcNAc-β1,2]-Man`, 5-sugar triantennary fork, `~65` heavy atoms):** Separates triantennary `FA3G3` even from biantennary `FA2G2`. Counter-score **`[+fork, -biantennary, -Man3]`**.
2. **AF3-First, Already-Installed-First Stack (No Blind Replication):**
   - **Primary structure & multi-state counter-scoring oracle:** Local **`AF3`** (`/opt/soft/alphafold3`) + **Hot-JAX `af3_hall`** (`11.5 s/step`, `5.3×` vs `Chai-1`). Do **NOT** install `OpenFold3` or `RF3` now; use installed `Boltz-2` / `Chai-1` only as optional sanity checks.
   - **Module 1 Head-to-Head:**
     - **Arm 1A:** Already-installed **`RFD4-Proteina v0.0.3`** (`10%` PLINDER, H-bond / `π`-stacking conditioning) on a standalone `3–5` sugar crop (`~120–150` tokens, avoiding Wave 5's `384`-token CTLD drift) + `LigandMPNN` (`0 Cys / 0 Pro`).
     - **Arm 1B:** **`Proteina-Complexa NV-Proteina-Complexa-Ligand-Target-160M-v1`** (Apache-2.0 / NVIDIA Open Model License) — **ONLY** if a manual Python 3.12 conda env clears `work`'s Ubuntu 20.04 `glibc 2.31` cleanly **without `uv` or Docker** within a `<= 1`-day timebox, swapping its `RF3` oracle for our local `AF3` + `LigandMPNN` (`0 Cys / 0 Pro`).
   - **Module 2 + Top-Down Attenuation Ladder:** Installed `RFD4-Proteina` + `SolubleMPNN` + `AF3` + `tmol 0.2.0` + `ReGlyco`, plus lightweight MIT **`StaB-ddG`** + **`ThermoMPNN/D`** (`~0.2 s/mut`; skip academic `Rosetta` and paid `FoldX`).
3. **`WT_LECTIN-*` Proline Waiver APPROVED:** Include `Human Gal-3C C173S` (`PDB 9GF1`, `138 aa`, `0 Cys`, strictly monomeric, Ca2+-independent, `LacNAc` `K_d ≈ 60–150 µM`) + pocket-dead `C173S/R186S` `-ctl` segregated strictly under **`WT_LECTIN-*`** (NEVER mix into *de novo* `0 Cys / 0 Pro` quotas).
4. **Execution Boundary:** **Phase 0 (`0 GPU-h`: Rule-6 dossiers + manual conda check) + Phase 1 Dry Run (`~2.5–4.0 GPU-h`) are APPROVED.** **STOP and report dry-run results to the user before launching Phase 2 production (`~16–24 GPU-h`).**

---

## 3. Verified Factor C 3D Geometry & Exact Residue Numbering (Do Not Re-Derive)

| Reference Structure (on `work`) | Length / Offset vs UniProt `P28175` | Key Site Indices & Verified Distances |
|---|---|---|
| `full_bare_model.cif` (`<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif`) | `994 aa` (offset **`-25`**) | `N523 = 498`, `N624 = 599`, `N767 = 742`; **`N523–N624 = 30.37 Å (ND2) / 29.01 Å (CA)`**; `N624–N767 = 100.91 Å` |
| `arm2_a3g3f_model.cif` (`<DATA_ROOT>/pd/runs/2026-11-24_N624_glyco_bench/targets/af3_out/arm2_a3g3f/arm2_a3g3f_model.cif`) | `215 aa` = UniProt `436–650` (offset **`-435`**) | `N523 = 88`, `N624 = 189`; `A3G3F` = chains `C..N` (`12` sugars, `146` heavy atoms; `NAG1` `5.8 Å`, `FUC` `8.9 Å`, `BMA` `16.1 Å`, terminal `GAL` `18.7–26.1 Å` from `N624 CA`; glycan centroid **`14.92 Å`** from `N624 CA`, **`47.47 Å`** from `N523 CA`) |

- **Module 2 `Sushi4` Anchor Patch (`CTLD`-distal, glycan-tolerant):**
  - UniProt **`SER614–GLU617`** + **`PRO630–ARG633`** (= **`589–592` / `605–608`** in `full_bare`; **`179–182` / `195–198`** in `arm2`).
  - Verified clearances: `dCTLD = 17.0–26.9 Å` heavy (`22.8–30.6 Å` CA) in `full_bare` / `18.6–26.5 Å` heavy (`28.9–38.5 Å` CA) in `arm2`; `dNonS4_fullEnzyme (Sushi3/Sushi5) = 4.6–9.5 Å` heavy (`7.3–14.8 Å` CA; `SER614` touches `Sushi5 THR696` at `4.61 Å` heavy / `7.29 Å` CA, `LYS631` touches `Sushi3 LEU356` at `5.43 Å` heavy) — making the `994-aa full_bare` `0`-clash filter mandatory! `dGlyCent = 18.0–26.4 Å`.
  - **Do NOT reuse Stage-1 `N624-B02` scaffolds** — they bind directly over `N624` and are `96/96` `ReGlyco` blocked.

---

## 4. Quantitative Biophysics & Hard Pitfall Guardrails

1. **Heterobivalent Avidity Math:** `K_{d,prot} ∈ 5–50 µM` (`Module 2`) + `K_{d,gly} ∈ 20–150 µM` (`Module 1`) + `C_eff ≈ 1.5–4 mM` -> **`K_{d,eff} ≈ 50–750 nM`** on glycosylated `N624`, while bare-target monomer dissociation (`k_off ≈ 2–20 s^-1`, `t_{1/2} < 0.35 s`) washes off completely in `< 2 s`.
2. **DON'T Shrink BSA in `RFD4`:** Across `n = 151` binders in `Overath 2025`, `min ΔSASA = 1,223 Å^2` and `ρ(ΔSASA, log K_d) = -0.084` (small backbones collapse instead of binding weakly). Design tight first (`60–85 aa`), then generate a **5-rung Top-Down Attenuation Ladder**:
   - `R0` (WT `+0.0`), `R1` (`+1.5–2.0`), `R2` (`+2.3–2.8`), `R3` (`+3.2–3.8`), `R4` (`+4.0–4.6 kcal/mol`), `R5_ctl` (interface-scrambled `-ctl`).
   - Mutate **ONLY** peripheral rim / H-bond residues (`0.15 <= RASA_complex <= 0.50`, `<= 2` contacts) to `Ala / Ser / Gln / Asn`, enforcing **`ThermoMPNN/D ddG_fold <= +0.5 kcal/mol`** (`+1.0` max ceiling).
3. **DON'T Rank Rungs by `AF3` `ipTM` / `ipSAE`:** `AF3` `ipTM`/`ipSAE` correlates at `ρ ≈ -0.02` with experimental `K_d`. Use `AF3` **solely** to verify pose preservation (`RMSD <= 1.5 Å`), and rank `ΔΔG_bind` with **`StaB-ddG` + `tmol 0.2.0` + `ThermoMPNN/D`**.
4. **DON'T Use `15+ aa` Linkers:** Because `N523` is only `29.01 Å` `CA–CA` (`20.3–27.9 Å` from `N523 ND2` [`25.7–27.7 Å` at `PRO630–ARG633`; down to `20.28 Å` `GLU617 CA -> N523 ND2` at `SER614–GLU617`]) in `full_bare`, enforce **directed terminus** (`d(term_CA, N624_glycan_cent) <= 20 Å`, geodesic around `Sushi4` to `N523 >= 36 Å`) + **`6–10 aa` linker** (`GGGGS` / `GGGSGGGS`, `L_c = 23–38 Å`).
5. **Mandatory Design & Ops Gates:**
   - **`full_bare_model.cif` (`994-aa`) clash screen:** heavy-atom clash `< 3.0 Å == 0` (explicitly guards `637–688` `Sushi4–Sushi5` neck).
   - **`ReGlyco N624` UNBLOCKED:** `acceptance_ratio >= 0.80` on `Module 2` (glycan must coexist freely with `Module 2`).
   - **Monomer & Self-Association Gate:** homodimer `AF3 ipTM < 0.25`; SEC-MALS design hygiene.
   - **Module 1 Exit-Vector & `arm2 A3G3F` Graft:** Open reducing-end cap (`Man C1–O1 RASA >= 0.40`, `Gal-GlcNAc` burial `>= 0.70`) + `0`-clash 3-antenna `arm2 A3G3F` graft.
   - **Sequence & Platform Rules:** `0 Cys / 0 Pro / 0 sequon` on all *de novo* constructs; ignore `RFD4` `ppi.pass` (known bug `#59`); check `nvidia-smi` before GPU work (assume lowest shared-GPU priority); company MS stays strictly on `work`; NEVER `git push` without asking.

---

## 5. Phased Execution Checklist & File Pointers

- [ ] **Phase 0 (`0 GPU-h`, APPROVED):**
  - Compile Rule-6 `file:line` dossiers: `docs/tool_dossiers/proteina_complexa.md`, `docs/tool_dossiers/stab_ddg.md`, `docs/tool_dossiers/thermompnnd.md`.
  - Test manual Py3.12 conda env for `Proteina-Complexa` (`glibc 2.31` on `work`, **NO `uv`**, **NO Docker**, `<= 1`-day timebox); install MIT `StaB-ddG` + `ThermoMPNN/D`.
- [ ] **Phase 1 Dry Run (`~2.5–4.0 GPU-h`, APPROVED):**
  - **Module 1 (`50` backbones = `25` Opt 1A + `25` Opt 1B):** A/B `RFD4-Proteina` (`Arm 1A`) vs `Proteina-Complexa` (`Arm 1B`, if conda passed) -> `LigandMPNN` (`0 Cys/0 Pro`) -> reducing-end RASA + `arm2 A3G3F` `0`-clash graft -> Hot-JAX `AF3` multi-state counter-scoring.
  - **Module 2 (`30` `RFD4` `arm2` backbones):** Target `SER614–GLU617` + `PRO630–ARG633` -> `full_bare` `0/0` clash + `ReGlyco >= 0.80` + directed-terminus gate -> `SolubleMPNN` -> `AF3` refold (`RMSD <= 1.5 Å`) -> `StaB-ddG` / `tmol` / `ThermoMPNN-D` 5-rung ladder dry-test.
  - **HARD STOP:** Report dry-run metrics to the user and await explicit GO before Phase 2.
- [ ] **Phase 2 Production (`~16–24 GPU-h`, NEEDS USER GO):** Scale winning Option (`1A`/`1B`) & Arm (`1A`/`1B`) + run `120` ternary `M1–[6/10 aa]–M2` `AF3` checks for apo non-collapse (`<= 10` intra-chain contacts) and intact `full_bare+N523+N624` (`0` `N523` contacts).
- [ ] **Phase 3 Wet Lab (`Batch 1 = 22` -> `Batch 2 = 12–14`):**
  - `Batch 1 (22)`: `12` M2 rungs (`2` scaffolds × `R0–R4 + R5_ctl`) + `6` M1 (`4` *de novo* + `WT_LECTIN-Gal3C-C173S` + `WT_LECTIN-Gal3C-R186S` `-ctl`) + `4` Batch-1 Scout Fusions (`Gal-3C C173S × R2/R3 × 6/10 aa`).
  - **Assay Gate:** SEC-MALS `>= 95%` monomer; immobilize Factor C, flow monomeric binder; target `>= 20×` avidity gain vs monomers, `>= 10×` signal drop on `N624Q`, and `50 mM` lactose washout (`Gal-3C` control).

| Resource | Path / Location | Role |
|---|---|---|
| Current State & Decisions | [docs/HANDOFF.md](file://<HOME>/Desktop/protein-design/docs/HANDOFF.md) | Live repo state (`<= 80` lines, UTC) |
| Project Rules & Conventions | [CLAUDE.md](file://<HOME>/Desktop/protein-design/CLAUDE.md), [docs/agent_playbook.md](file://<HOME>/Desktop/protein-design/docs/agent_playbook.md) | Hard rules, server hygiene, dry-run loop |
| Verified Biophysics Synthesis | [heterobivalent_avidity_attenuation_2026.md](file://<HOME>/Desktop/protein-design/reference/literature/papers/heterobivalent_avidity_attenuation_2026.md) | `41`-full-text avidity, linker, `ddG` benchmark synthesis |
| Existing Tool Dossiers | [rfd4_proteina.md](file://<HOME>/Desktop/protein-design/docs/tool_dossiers/rfd4_proteina.md), [rfd4_glycan_scout.md](file://<HOME>/Desktop/protein-design/docs/tool_dossiers/rfd4_glycan_scout.md), [reglyco_glycoshape.md](file://<HOME>/Desktop/protein-design/docs/tool_dossiers/reglyco_glycoshape.md) | Exact CLI/YAML flags & ReGlyco usage |
