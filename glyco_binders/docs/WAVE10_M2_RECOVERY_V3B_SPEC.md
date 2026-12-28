# Wave 10 Track A-v3B Biophysical Ruling & Dry-Run Spec (`M2` Rigid-Anchor Recovery)

**Author:** Platinum (`Pt`, Protein Design Scientific Director) | **Date:** `2026-11-27` | **Campaign:** `N624-G01` (Factor C `P28175`)
**Trigger:** Track A-v3 Step-0 apo AF3 gate (`305..611`, `51 s`) cleanly aborted `Option V3-A` (`lccl_ca_rmsd = 0.4820 A`, `sushi4_ca_rmsd = 0.4115 A`, **but `lccl_s4_ca_rmsd = 15.3011 A > 2.00 A`, `0/33` contact recall**), corroborated by `full_bare_confidences.json` PAE (`LCCL <-> Sushi4` inter-PAE = `9.66 A`, med `9.50 A` vs `Sushi4 <-> Sushi5_core` = **`7.55 A`**, med `6.90 A`, p10 `3.60 A`, min `1.50 A`; rigid single domains `LCCL = 2.87 A`, `Sushi4 = 3.00 A`, `Bchain_SP = 4.02 A`, `Sushi5_core = 4.17 A`).
**Hard Guardrails:** Stage-1 `N624-B02` FROZEN & untouched; `0 Cys / 0 Pro / 0 N-X-S/T sequon`; `WT_LECTIN-*` Pro waiver segregated; NO AF3 structural templating of flexible hinges; all server temps in `<DATA_ROOT>/tmp`; `<= 30 min` dry run with `argon_audit.py --check-round` gates.

---

## Executive Ruling (1-Line Recommendation)

**DEFAULT PICK (`Step-0 Gated V3-B -> Auto-Fallback V3-F`):** Run a **`30 s` Step-0 apo AF3 rigidity gate** on disulfide-complete **`Sushi4+Sushi5` (`549..726`, `178 aa`, cut cleanly BEFORE `C727–C860`)** and **`CTLD+Sushi4+Sushi5` (`411..726`, `316 aa`)**: if `Sushi4+Sushi5_core CA RMSD <= 2.5 A` (recall `>= 60%`), execute **`Option V3-B` (`Pocket #4` `Sushi4+Sushi5`, `1,104 A^2` SASA, `16.7%` hyd, `N624`-selective, `d_CTLD >= 24.9 A`)**; if `Sushi4–Sushi5` also hinges (`> 2.5 A`), **auto-fallback inside the same `<= 30 min` dry run to `Option V3-F` (single rigid domain `LCCL 305..399`, `intra-PAE = 2.87 A`, proven `0.48 A` RMSD, `Patch #2_wide` `989 A^2` SASA, `31.6%` hyd) with a mandatory `N624`-directed terminus gate (`d_term_n624 <= 28 A`, `d_term_n523 >= 32 A`)**.

---

## 1. Quantitative 3D Structural & Disulfide Audit (`full_bare_model.cif` + `arm2_a3g3f_model.cif`)

### 1.1 Critical Disulfide & Boundary Discovery (`C727–C860` Inter-Domain Bond!)
Heavy-atom SG–SG audit (`< 3.0 A`) across `fb 545..994`:
- `Sushi4 (549..611)`: **`551–596` (`2.06 A`), `582–609` (`2.05 A`)** -> `4` Cys, `2` intact SS.
- `Sushi5 (612..726)`: **`615–710` (`2.08 A`), `695–723` (`2.03 A`)** -> `4` Cys, `2` intact SS.
- **`fb 727 (UniProt C752)` forms an inter-domain disulfide with `fb 860 (UniProt C885)` inside `Bchain_SP` (`d = 2.10 A`)!**
  - **Mandatory Construct Rule:** Any `Sushi5` construct **MUST terminate at `fb 726` (UniProt `751`), NEVER `728`** -> `549..726` (`178 aa`, `8` Cys = `4` SS, `0` unpaired) and `411..726` (`316 aa`, `14` Cys = `7` SS, `0` unpaired).
- `LCCL (305..399)`: `306–329` (`2.14 A`), `325–349` (`2.16 A`) -> `4` Cys, `2` intact SS, `0` unpaired (`305..611` = `14` Cys, `7` SS).

### 1.2 Fundamental Theorem on `Sushi4` Alone (`Option V3-H` Exhaustively Ruled Out)
Scanning ALL `11` hydrophobic residues on `Sushi4 (549..611)` proves **ZERO unobstructed single-domain hydrophobic patches remain once `N624 A3G3F` is present**:
- The only `2` hydrophobic residues `>= 5 A` from neighboring domains are **`602 (TRP627)` (`d_gly12 = 3.0 A`)** and **`605 (PRO630)` (`d_gly12 = 5.6 A`)** — occupied by `N624 A3G3F` (Stage-1 bare-Asn site).
- ALL `9` remaining hydrophobic residues sit `2.70–4.46 A` inside interdomain packing seams: `554 PRO (4.44 A to LCCL 331)`, `556 PRO (3.35 A)`, `557 LEU (4.46 A)`, `564 LEU (3.44 A)`, `584 VAL (4.05 A to Sushi5 681)`, `585 LEU (2.70 A to Sushi5 612)`, `587 TYR (3.49 A to 678)`, `588 LEU (3.86 A to 674)`, `610 ILE (3.47 A to 612)`.
- **AF3 `full_bare` Structural Templating Ruling (STRICTLY FORBIDDEN):** Passing `full_bare_model.cif` as an AF3 template to clamp `LCCL–Sushi4` (`inter-PAE = 9.66 A`, swung `15.30 A` apart without template) artificially hallucinates cleft rigidity that does not exist in solution, violating orthogonal fold-back validation. **Never template a hinged interface.**

### 1.3 Quantitative Comparison of All Four Candidate Options

| Option | Target Domain(s) & Disulfide Integrity | Intra / Inter PAE (`full_bare`) | Best Patch Intact SASA / Hyd % (`A^2`) | `R_void` (`A`) | Reach & Selectivity: `d_N624_glycent` vs `d_N523` vs `d_N767` | Clearances: `d_gly12` / `d_CTLD` | RFD4 Crop (`<= 384` tok) & AF3 Speed | Verdict |
|---|---|---|---|---:|---|---|---|---|
| **V3-B (`Sushi4+Sushi5` `Pocket #4`, `549..726` / `411..726`)** | `549..726` (`178 aa`, `4` SS, `0` unpaired) / `411..726` (`316 aa`, `7` SS, `0` unpaired) | `S4=3.00`, `S5c=4.17` / **`S4<->S5c = 7.55 A` (med `6.90`, p10 `3.60`, min `1.50`; `16` non-cov res pairs `< 4.5 A`, cov `611->612`)** | **`1,103.7 A^2`** (`16.7%` hyd = `184.5 A^2`: `I610,I613,Y587`; `pLDDT 90.6`) | `14.3` | **BEST:** Surf **`26.4–29.5 A` to `N624`** (open line-of-sight `2.98 A`) vs **`34.0–36.5 A` to `N523`** (blocked by `S4` `0.45 A`!) / `N767 >= 56 A`; **zero hinge to `N624`** | **`14.6 A` / `24.9 A`** (farthest from CTLD) | `R=27 A`: `120+146+90 = 356` tok (`0` walls `<27.3 A`); AF3 `549..726` bare `bkt 384` (`~6 s`), `+A3G3F` `bkt 512` (`~11 s`), `411..726` bare `bkt 512` (`~11 s`) | **PRIMARY (Step-0 Gated: `S4+S5c RMSD <= 2.5 A`)** |
| **V3-F (Single Rigid `LCCL` `305..399`, `Patch #2_wide`)** | `305..399` (`95 aa`, `2` SS, `0` unpaired) | **`LCCL = 2.87 A`** (ALREADY PROVEN **`0.4820 A`** apo RMSD!) / `LCCL<->S4 = 9.66 A` (hinged, **irrelevant to M2 binding**) | **`988.5 A^2`** (**`31.6%` hyd = `311.9 A^2`**: `L377=108, L381=71, P359=69, A355=37, L358`; `pLDDT 83.5–91.2`) | **`14.7`** | **CAUTION:** Hotspots `34–51 A` from `N624` vs `27–38 A` from `N523` (closer to `N523`!), but binder `Sushi4`-facing rim reaches **`25.3 A` to `N624`** vs `29.0 A` to `N523` (`N767 >= 79 A`); **must enforce directed-terminus `N624 < N523 - 4 A` gate** | **`10.5 A` / `11.3 A`** (`17.8–37.6 A` on hotspots) | `R=26 A`: `144+146+85 = 375` tok (`0` walls `<26.1 A`); AF3 `LCCL` `bkt 256` (`~4 s`), `305..611` bare `bkt 512` (`~11 s`), `+A3G3F` `bkt 768` (`~30 s`) | **AUTO-FALLBACK #1** (fires automatically if V3-B fails 30 s Step-0 gate!) |
| **V3-G (`Sushi5_core` alone or `Bchain_SP`)** | `Bchain_SP 729..994` (`266 aa`); `S5_core` discontinuous around disordered loop `630..669` (`pLDDT 38–53`) | `Bchain_SP = 4.02 A`; `S5c = 4.17 A` | `S5c` Patch #1 `1,066.7` (`19.1%`), Patch #2 `620.0` (`17.6%`) | `11.2–11.5` | **FAILS SELECTIVITY/REACH:** `Bchain_SP` min dist to `N624` = **`75.92 A`** (`2.7x` out of reach); `S5c` Patch #1 (`32.3` vs `26.8 A`) & #2 (`23.0` vs `19.7 A`) are **BOTH closer to `N523` than `N624`!** | `S5c`: `13.3 / 16.2 A` | n/a | **REJECT** |
| **V3-H (`Sushi4` single-domain or templated `305..611`)** | `549..611` (`63 aa`) | `S4 = 3.00 A` | `0` unobstructed hydrophobic patches (`<= 13.9%` hyd without `LCCL`/`S5` seams) | `<= 11.2` | `d_glycent = 21–27 A` | Blocked by `A3G3F` (`3–5.6 A`) or seams (`2.7–4.5 A`) | Templating `305..611` violates orthogonal oracle rule | **REJECT** |

**Why `Step-0 Gated V3-B -> Auto-Fallback V3-F` Dominates:**
1. **`V3-B` (`Sushi4+Sushi5`, `549..726`)** is the **only anchor with zero inter-domain hinge to `N624`**, maximum `N624`-vs-`N523` selectivity (`Sushi4` physically blocks `N523`), maximum `CTLD` separation (`24.9 A`), and `16` non-covalent interdomain contacts (`inter-PAE p10 = 3.60 A`). Testing its rigidity in Step 0 costs only **`30 seconds`**.
2. **If `Sushi4–Sushi5` also swings `> 2.5 A` in apo AF3**, automatically executing **`V3-F` (`LCCL 305..399` single rigid domain)** eliminates ALL inter-domain hinge risk (`0.48 A` proven RMSD, `31.6%` hydrophobic SASA — highest binder hit rate on Factor C!), while our hard `N624`-directed terminus gate (`d_term_n624 <= 28.0 A`, `d_term_n523 >= 32.0 A`) mitigates `LCCL`'s proximity to `N523`.

---

## 2. Exact Track A-v3B Dry-Run Protocol (`<= 30 min` on `work`, `ALLOW_COEXIST_MD=1`)

**Run ID:** `2026-11-27_n624_wave10_m2_v3b` | **Script:** `scripts/design/n624_wave10_m2_v3b.py`

### Step 0 — `30 s` Apo AF3 Rigidity Router (`Sushi4+Sushi5` vs Auto-Fallback `LCCL`)
- Slice `549..726` (`178 aa`, `4` SS, `0` unpaired Cys) and `411..726` (`316 aa`, `7` SS, `0` unpaired Cys) sequences & MSAs from `full_bare_data.json`.
- Run single-seed apo AF3 on `549..726` (`bucket 256`, `~8 s`) and `411..726` (`bucket 384`, `~18 s`).
- Compute `s4_s5c_ca_rmsd` across `Sushi4 (549..611) + Sushi5_core (612..629, 670..726)` (`138` CAs, **excluding** disordered loop `630..669`) and non-covalent `S4–S5_core` contact recall (`16` native residue pairs `< 4.5 A` in `full_bare_model.cif`).
- **Deterministic Routing Decision (written to `step0_router.json`):**
  - **IF `s4_s5c_ca_rmsd(549..726) <= 2.50 A` AND `s4_s5c_ca_rmsd(411..726) <= 2.50 A` AND `contact_recall >= 0.60`:** lock **`ACTIVE_ARM = V3B_S4S5`**.
  - **ELSE:** log `V3B_HINGE_DETECTED` and auto-switch immediately to **`ACTIVE_ARM = V3F_LCCL`** (which ALREADY passed Step 0 with `lccl_ca_rmsd = 0.4820 A`!).

### Step 1 — Void-Centered `real_seq` Full-12-Sugar RFD4 Generation (`~11 min`)
- **RFD4-Proteina v0.0.3** (`num_replicates=24`, `batch_size=2`, `recycle_strategy=thinking_medium`, `compile_lengths=null`, `~metrics`, `real_seq` ONLY, all `12` `A3G3F` sugars = `146` heavy atoms + `12` `_struct_conn` bonds):
  - **If `V3B_S4S5` (`seed=3301`):** Void-centered `R = 27.0 A` around `(-17.9, -37.9, 8.9)` + full `Sushi4 (549..611)` (`min_seg_len=5`) -> **`120` prot res** in `6` runs `[(327,331), (379,385), (549,616), (637,644), (668,688), (708,718)]` (`min_omit = 27.34 A`), **`70–90 aa`** binder -> **`356 <= 384` tokens**. `10` Hotspots (fb / UniProt): **`558(583), 559(584), 587(612), 608(633), 610(635), 611(636), 613(638), 712(737), 713(738), 715(740)`**.
  - **If `V3F_LCCL` (`seed=3302`):** Void-centered `R = 26.0 A` around `(-6.6, -28.0, -11.6)` + full `LCCL (305..399)` (`min_seg_len=5`) -> **`144` prot res** in `6` runs `[(305,408), (549,558), (569,583), (592,596), (598,602), (604,608)]` (`min_omit = 26.05 A`), **`68–85 aa`** binder -> **`375 <= 384` tokens**. `10` Hotspots (fb / UniProt): **`355(380), 357(382), 358(383), 359(384), 377(402), 379(404), 380(405), 381(406), 382(407), 385(410)`**.
- **Pre-MPNN Biophysical Gates (evaluated on TRUE `full_bare_model.cif` + TRUE 12-sugar `arm2_a3g3f_model.cif`):**
  - `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`),
  - `full_bare_clash_25A == 0` AND `full_bare_clash_3A <= 2`, `a3g3f_glycan_clash_3A == 0`, `min_dist_n624_nd2 >= 8.0 A`,
  - **BSA Gate:**
    - `V3B_S4S5`: `anchor_bsa_total >= 1,200 A^2` (on `549..629 + 670..726`, excluding disordered loop `630..669`) AND `sushi4_bsa >= 450 A^2` AND `sushi5_core_bsa >= 300 A^2`,
    - `V3F_LCCL`: **`lccl_bsa >= 1,100 A^2`** (strictly on single rigid domain `LCCL 305..399`!),
  - **Directed-Terminus Gate:** `d_term_n624_glycent <= 28.0 A`, `term_rasa_complex >= 0.40`, AND **`d_term_n523_ca >= 32.0 A`** (for `V3F_LCCL`, additionally enforce `d_term_n624_glycent <= d_term_n523_ca - 4.0 A` to guarantee `N624`-directed linker exit!).
- **Step-1 Breaker:** Require `>= 3/24` BBs passing (`fb3 <= 2`, `gly3 == 0`, `glob == 1`, `bsa >= 1,000 A^2`); if `0/24` pass, **STOP**.

### Step 2 — Multi-Chain SolubleMPNN (`~1.5 min`)
- Shortlist top `<= 8` distinct passing BBs; run `SolubleMPNN` (`--bias_AA "C:-100,P:-100,A:-0.5"`, `8` samples/BB); keep top `2` unique `0/0/0` (`ala_frac <= 0.25`) sequences per BB (`<= 16` seqs).

### Step 3 — Fast Rigid-Target + CTLD-Competition AF3 Triage (`~4.5 min`)
- Hot-JAX AF3 (`num_recycles=3`, `num_diffusion_samples=1`, `buckets=[256, 384, 512, 768]`, `seed=1`):
  1. **Primary single/module screen (`<= 16` seqs, `~1.5 min`):**
     - `V3B_S4S5`: `549..726` bare (`263` tok, `bkt 384`, `~6 s/seq`) -> pass `anchor_ipTM >= 0.60, ipSAE >= 0.25, m2_s4_c45 >= 10, m2_s5c_c45 >= 6`.
     - `V3F_LCCL`: `305..399` bare (`180` tok, `bkt 256`, `~4 s/seq`) -> pass `lccl_ipTM >= 0.65, ipSAE >= 0.30, m2_lccl_c45 >= 15`.
  2. **CTLD-competition screen on top `<= 8` distinct passing BBs (`~1.5 min`):**
     - `V3B_S4S5`: `411..726` bare (`401` tok, `bkt 512`, `~11 s/seq`),
     - `V3F_LCCL`: `305..611` bare (`392` tok, `bkt 512`, `~11 s/seq`).
     - **Gate:** `ctld_comp_ipTM >= 0.55`, **`fusion_ctld_c45 == 0`**, `full_bare_clash_3A <= 5` (mapped onto `full_bare_model.cif` via the anchor domain `Sushi4` for V3-B or `LCCL` for V3-F!).
- **Step-3 Circuit Breaker:** If `0` distinct BBs pass `ctld_comp_ipTM >= 0.45` with `fusion_ctld_c45 == 0`, **STOP** (`ROUND_FAILED`) — if `V3B_S4S5` was active, log failure and recommend `V3F_LCCL` next.

### Step 4 — Orthogonal 3-Seed `+A3G3F` Validation, Controls & CPU `ReGlyco` (`~10 min` + `~20 s` CPU)
- Select top `<= 4` distinct passing BBs (`1` seq/BB) + **`2` matched interface-scrambled negative controls** (`*_r5_ctl`, `is_ctl=1`, `0/0/0`).
- Run orthogonal AF3:
  1. **Glyco complex (`+12-sugar A3G3F` at `N624`):**
     - `V3B_S4S5`: `549..726 + A3G3F` (`409` tok, `bkt 512`, `3` seeds on passers; `1` seed on controls) + `411..726 + A3G3F` (`547` tok, `bkt 768`, `1` seed confirmation of `ctld == 0` with glycan!),
     - `V3F_LCCL`: `305..611 + A3G3F` (`538` tok, `bkt 768`, `3` seeds on passers; `1` seed on controls; verify `LCCL`-aligned `full_bare_clash_3A == 0` AND `a3g3f_glycan_clash_3A == 0`!).
  2. **`apo` monomer** (`seed=1`, `bkt 256`: `apo_pLDDT >= 75.0`, `apo_ca_rmsd <= 2.0 A`),
  3. **`homodimer`** (`seed=1`, `bkt 256`: `homodimer_ipTM < 0.25`),
  4. **Offline CPU `ReGlyco`** (`A:624` & `A:523`, `100` frames on `full_bare`-mapped complex PDB).
- *(No `af3_hall` in this `<= 30 min` dry run! Only run normalized-clash fixed-seed `af3_hall` in a follow-up if `0` pass `0.70` directly AND `>= 1` hits `0.45 <= ipTM < 0.70, ctld == 0, fb3 <= 2`.)*

---

## 3. `argon_audit.py --check-round` Pass Criteria & Stop Boundary

Apply the 3-line `n_cand == 0` fix in `argon_audit.py:1030` (`WAVE10_M2_RECOVERY_V3_DIAGNOSIS.md §1.3`), then audit BOTH `m2_v3b_summary.tsv` and `m2_v3b_promoted.tsv`:
```bash
python3 agents/argon-reviewer/tools/argon_audit.py \
  --check-round <m2_v3b_promoted.tsv> --profile m2_anchor --min-pass-count 2 \
  --check-sequences <m2_v3b_promoted.tsv> --name-col design_id --forbid-sequon
```

- **Hard Per-Candidate Gates (ALL mandatory):**
  - Primary rigid-target `ipTM >= 0.70`, `ipSAE >= 0.35`, CTLD-competition `ipTM >= 0.70` (3-seed glyco mean `>= 0.70`, min seed `>= 0.65`),
  - Anchor contacts: `V3B_S4S5`: `m2_sushi4_c45 >= 10` & `m2_sushi5c_c45 >= 6`; `V3F_LCCL`: `m2_lccl_c45 >= 15`; **BOTH: `fusion_ctld_c45 == 0` (3-seed max `== 0`)**,
  - `full_bare_clash_3A == 0` (mapped on anchor domain), `a3g3f_glycan_clash_3A == 0`, `anchor_bsa >= 1,100 A^2`,
  - `binder_pLDDT >= 80.0`, `apo_pLDDT >= 75.0`, `apo_ca_rmsd <= 2.0 A` (`apo_monomer_ok == 1`), `homodimer_ipTM < 0.25`,
  - `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`),
  - `reglyco_n624_accept >= 0.80`, `reglyco_n523_accept >= 0.90`, `d_term_n624_glycent <= 28.0 A`, `d_term_n523_ca >= 32.0 A` (`V3F_LCCL`: `d_term_n624 <= d_term_n523 - 4.0 A`), `cys_cnt == pro_cnt == sequon_cnt == 0`.
- **Mandatory Control Sanity:** Both `*_r5_ctl` controls MUST fail (`ipTM < 0.35`; else `ASSAY_INVALID` exit `3`).
- **Round Promotion & Stop Boundary:** `>= 2` passing candidates across **`>= 2` unique `parent_backbone_id`s** + both `r5_ctl` controls must exit `0` (`ACCEPTED`). Stop after dry run and report before scaling or ternary `[WT_Gal3C-C173S]–[linker]–[M2]` fusion assembly.
