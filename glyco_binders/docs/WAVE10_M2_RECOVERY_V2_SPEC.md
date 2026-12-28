# Wave 10 Track A-v2 M2 Recovery Addendum (`Sushi4` Anchor — CTLD-Resistant & 12-Sugar-Aware)

**Author:** Platinum (`Pt`, Protein Design Scientific Director) | **Date:** `2026-11-27` | **Campaign:** `N624-G01` (Factor C `P28175`)
**Trigger:** Mandatory Per-Small-Round Biophysical Circuit Breaker (`AGENTS.md`) after Track A1 + A2 exited `2` (`ROUND_FAILED`, `0/8` passers; assay controls valid).
**Parent Spec:** `glyco_binders/docs/WAVE10_M1_M2_RECOVERY_SPEC.md` | **Host:** `work` (A100-80GB, `ALLOW_COEXIST_MD=1`).
**Hard Guardrails:** `0 Cys / 0 Pro / 0 N-X-S/T sequon`; Stage-1 `N624-B02` untouched; all temps in `<DATA_ROOT>/tmp`; stop after dry run for `argon_audit.py --check-round` before scaling/attenuation.

---

## 1. Root-Cause Diagnosis of Track A1 + A2 (`0/8` Passers)

### 1.1 Why CTLD Stole Both A1 & A2 Binders (`fusion_ctld_c45 = 21–74`)
- **Track A1 (`a1_s01_035_sol2`, `66 aa`):** Successfully climbed to `sushi4_ipTM = 0.6700`, `pLDDT = 89.50`, `full_bare_clash_3A = 0`, `apo_pLDDT = 86.32` (`RMSD = 0.72 A`), `rg_norm = 2.28`, `ReGlyco N624 = 0.9837` / `N523 = 1.0000` on `Sushi4(549..632)+A3G3F` — **yet collapsed onto CTLD on `arm2_n624_a3g3f`** (`arm2_binder_vs_target_iptm = 0.1000`, `m2_sushi4_c45 = 0`, `fusion_ctld_c45 = 21`, `sushi4_bsa = 0.0`). Meanwhile `a1_s01_035_sol1` drifted onto CTLD (`32` contacts) and homodimerized (`homodimer_ipTM = 0.7400`; `sol2` sat on the cliff at `0.2500`).
- **Biophysical Cause:** `CTLD (138 aa)` is `2.2x` larger and more concave than the convex `63-aa` `Sushi4` CCP domain. Because Track A1 omitted `CTLD` from AF3's neural forward pass (`full_bare_model.cif` clash ref penalized only steric overlap, NOT CTLD binding attraction) and `a1_s01_035_sol2` had low interface PAE confidence (`sushi4_ipSAE = 0.1139`), AF3 abandoned `Sushi4` for `CTLD` as soon as both domains coexisted in `arm2_n624_a3g3f`.
- **Track A2:** RFD4's `14 A` crop included only fragmented CTLD edges and SolubleMPNN applied zero negative selection against CTLD, so A2 sequences likewise drifted onto `CTLD` (`fusion_ctld_c45 = 69–74`).

### 1.2 Why Track A2 (`65–95 aa`) Hit `gly_ok = 1/24` and `fb_ok = 2/24`
Direct 3D clearance audit on `colab/inputs/full_bare_model.cif` + grafted 12-sugar `arm2_a3g3f_model.cif` (`Sushi4 63-CA RMSD = 0.840 A`) exposes the exact geometric defect in `prep_m2_sushi345_crop.py`:
1. **Invisible Distal-8-Sugar Collision:** `m2_sushi345_glycore_open_crop.cif` included ONLY the `4`-sugar core (`C..F`, `49` heavy atoms) and **omitted all `8` distal sugars (`G..N`, `97` heavy atoms)**. In `OPEN_HOTSPOT_RESIDUES_FULL_BARE = (592, 593, 594, 605, 607, 608)`:
   - `605 (PRO630)` sits **`5.7 A`** from the `4`-sugar core (`NAG/FUC`),
   - `593 (THR618)` and `594 (VAL619)` sit **`8.4 A`** and **`10.6 A`** from the **missing distal `8` sugars (`G..N`)**!
   - Consequently, `65–95 aa` domains (`~22–28 A` diameter) grew straight through the invisible distal antennae (`gly3 = 5..693` clashes -> `gly_ok = 1/24`) and slammed into `Sushi3/5` (`fb_ok = 2/24`, `keep = 0/24`).
2. **Oversized Upper Length (`85–95 aa`):** In the `Sushi3–4–5` corridor, `62–82 aa` matches the verified globular/high-BSA sweet spot (`a1_s01_035_sol2` at `66 aa` hit `rg_norm = 2.28`, `0` clash), whereas `85–95 aa` exceeds the `Sushi3/5` wall spacing.
3. **3D Void Scan Reveals Unobstructed Cavity 1 on `Sushi4`:** Scanning all `63` `Sushi4` residues against all `931` non-Sushi4 Factor C atoms + all `12` `A3G3F` sugars identifies a cohesive `6`-residue open patch (**Cavity 1**) opening into an **`18.9 A`-radius (`37.8 A`-diameter) obstacle-free solvent void**:
   - **`CAVITY1_HOTSPOT_RESIDUES_FULL_BARE = (558, 559, 592, 607, 608, 609)`** = UniProt **`GLU583, ASN584, GLU617, PRO632, ARG633, CYS634`**.
   - Verified heavy-atom clearances for ALL 6 residues:
     - `558 (GLU583)`: `dOther=7.82 A`, `dCTLD=25.9 A`, `dCore4=20.2 A`, `dDist8=24.8 A`
     - `559 (ASN584)`: `dOther=8.79 A`, `dCTLD=24.9 A`, `dCore4=23.4 A`, `dDist8=24.7 A`
     - `592 (GLU617)`: `dOther=8.56 A`, `dCTLD=17.0 A`, `dCore4=13.3 A`, `dDist8=12.3 A` *(glycan-facing edge keeping `d_term_glycent <= 28 A` reachable)*
     - `607 (PRO632)`: `dOther=9.48 A`, `dCTLD=21.3 A`, `dCore4=12.5 A`, `dDist8=17.3 A`
     - `608 (ARG633)`: `dOther=8.15 A`, `dCTLD=25.4 A`, `dCore4=14.3 A`, `dDist8=21.2 A`
     - `609 (CYS634)`: `dOther=7.05 A`, `dCTLD=24.5 A`, `dCore4=18.8 A`, `dDist8=22.3 A`
   - *(Explicitly excludes `593/594` [`8.4 A` to distal sugars], `605` [`5.7 A` to root NAG], and `610` [`3.47 A` to Sushi5]!)*
4. **All `12` `A3G3F` Sugars Fit Inside RFD4's `384`-Token Budget:** Tightening the Sushi3/5 steric shell to **`radius = 10.0 A`, `max_residues = 156`** (`63` Sushi4 + `93` immediate neighbors) + **all `12` `A3G3F` sugars (`C..N`, `146` heavy atoms)** + **`62–82 aa` binder** = **`384` tokens exact**!

---

## 2. Architecture Trade-Off: Direct `arm2_n624_a3g3f` vs 2-State `Sushi4+A3G3F / CTLD-Decoy`

| Criterion | **Option 1 (DEFAULT PICK): Direct `arm2_n624_a3g3f` + Lazy `homodimer`** | **Option 2 (Rejected): 2-State `Sushi4+A3G3F` (+) vs `CTLD-only` (-)** |
|---|---|---|
| **Tokens & JAX Bucket** | Pos: `215 + (66..82) + 146 = 427..443` (**bucket `512`**); Lazy Neg `homodimer`: `132..164` (**bucket `256`**) | Pos: `296..312` (**bucket `384`**); Lazy Neg `CTLD (138)`: `204..220` (**bucket `256`**) |
| **GPU Speed (A100-80GB)** | `~22 s` + `~5 s / 4` (lazy homodimer) = **`~23.5 s/step`** | `~12 s` + `~6.5 s / 3` = **`~14.2 s/step`** (`1.6x` faster) |
| **Falsifying Evidence from A1** | **Eliminates train-eval gap:** `CTLD (1..138)`, `Sushi4 (139..201)`, and `N624 A3G3F (C..N)` compete in the **same AF3 diffusion pass**; simultaneously suppresses `homodimer_ipTM` (`0.74 -> < 0.25`). | **Falsified by `a1_s01_035_sol2`:** `sol2` drifted to CTLD (`fusion_ctld_c45=21`) at **`arm2_binder_vs_target_iptm = 0.10`**. A separate `CTLD-only` decoy already sees `ipTM ~ 0.10–0.15` and gives near-zero gradient against low-confidence CTLD theft! |
| **Code Effort in `af3_hall`** | **<= 18 lines** (register 3 `@register_loss` wrappers around metrics ALREADY computed in `extract_state_context`). | Similar code + higher risk of repeating A1's exact `0.67 -> 0.10` CTLD-collapse failure. |

**Decision:** Lock **Option 1 (Direct `arm2_n624_a3g3f` + Lazy `homodimer`)**. Never again optimize M2 on isolated `Sushi4` without `CTLD` in the same forward pass.

---

## 3. Minimal Surgical Code Extensions (`<= 35` Lines Total for `Neon`)

1. **Three Per-State Losses in `scripts/hallucination/af3_hall/scoring.py` (`~18` lines, zero breaking changes):**
   All input keys (`arm2_ctld_contacts`, `sushi4_contacts`, `glycan_contacts_45`, `glycan_iptm`) are **already computed** in `extract_state_context()` (`scoring.py:664–780`) when `sushi4_res_range: [139, 201]` and `ctld_res_range: [1, 138]` are set! Register:
   - `@register_loss("arm2_ctld_pen")`: `return float((0.25 if ctx["arm2_ctld_contacts"] > 0 else 0.0) + 0.02 * min(float(ctx["arm2_ctld_contacts"]), 50.0))` *(step wall at `1` CTLD contact + smooth repulsion up to `1.25`)*.
   - `@register_loss("sushi4_contact_loss")`: `return float(max(0.0, 1.0 - float(ctx["sushi4_contacts"]) / 14.0))` *(smoothly rewards up to `14` distinct Sushi4 residues within `4.5 A` = `~35–50` heavy-atom contacts & `>= 1,100 A^2` BSA)*.
   - `@register_loss("glycan_avoid")`: `return float(min(float(ctx["glycan_contacts_45"]) / 15.0, 1.5) + float(ctx["glycan_iptm"]))` *(prevents M2 from stealing `N624 A3G3F`, preserving `ReGlyco >= 0.80`)*.
   - **Verified Anti-CTLD Energy Barrier:** Under weights `protein_iptm=2.2, ipsae_min=1.2, sushi4_contact_loss=1.2, arm2_ctld_pen=1.5`, even a hypothetical `0.80`-ipTM / `0.50`-ipSAE CTLD decoy (`sushi4_contacts=0`, `ctld=40`) incurs subtotal loss **`3.815`**, strictly worse than a weak `0.25`-ipTM Sushi4 starter (`sushi4_contacts=10`, `ctld=0`, subtotal **`3.07`**) and a `0.75`-ipTM Sushi4 winner (**`1.210`**).
2. **Cavity-1 + Full 12-Sugar `A3G3F` Crop Option in `scripts/colab/prep_m2_sushi345_crop.py` (`~17` lines):**
   - Add `--cavity1-fullgly` flag building `m2_sushi345_fullgly_cavity1_crop.cif`:
     - `radius_a=10.0`, `max_residues=156`, `seg_min=62`, `seg_max=82`,
     - `hotspot_res=(558, 559, 592, 607, 608, 609)`,
     - Graft ALL `12` `A3G3F` sugar chains `("C","D","E","F","G","H","I","J","K","L","M","N")` (`146` heavy atoms) with all `12` covalent `_struct_conn` bonds (`A:599 ND2->C`, `C:O4->D`, `C:O6->E`, `D:O4->F`, `F:O3->G`, `F:O6->H`, `G:O2->I`, `G:O4->J`, `H:O2->K`, `I:O4->L`, `J:O4->M`, `K:O4->N`; `MAN` chem_comp = `'D-SACCHARIDE, ALPHA LINKING'`). Assert `max_total_tokens_with_binder <= 384`.

---

## 4. Exact Track A-v2 Dry-Run Protocol (~34 min on `work`, `ALLOW_COEXIST_MD=1`)

Run **Step A-v2b first** (to supply a fresh 0-clash Cavity-1 second backbone), then **Step A-v2a** (`2` distinct backbones in direct `arm2_n624_a3g3f` + lazy `homodimer` `af3_hall`):

### Step A-v2b — Cavity-1 Full-12-Sugar RFD4 Diversity Scout (~14 min)
- **RFD4-Proteina v0.0.3:** `inputs=m2_sushi345_fullgly_cavity1_crop_spec.yaml` (`62–82 aa`, `<= 384` tokens), `num_replicates=24`, `batch_size=2`, `seed=3101`, `recycle_strategy=thinking_medium`, `compile_lengths=null`, `~metrics` (~7 min).
- **Pre-MPNN Gates:** `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`), `sushi4_bsa_total >= 1,100 A^2`, `full_bare_clash_25A == 0` & `full_bare_clash_3A <= 2`, `a3g3f_glycan_clash_3A == 0` (all 12 sugars), `min_dist_n624_nd2 >= 8.0 A`, `directed_term_ok == 1` (`d_term_glycent <= 28.0 A`, `term_rasa >= 0.40`).
- **Multi-Chain SolubleMPNN:** Top `<= 6` distinct passing backbones × `8` samples -> keep top `2` unique `0/0/0` (`ala_frac <= 0.25`) per BB (~1 min).
- **Quick `arm2_n624_a3g3f` Triage:** Single-seed AF3 on `arm2_n624_a3g3f` for top `<= 6` sequences (`1` per BB, ~6 min). Select top `1` distinct passing Cavity-1 sequence (`m2_sushi4_c45 >= 15`, `full_bare_clash_3A <= 5`, highest `arm2_binder_vs_target_iptm`) as **Seed #2** for Step A-v2a (fallback if `0` pass RFD4: `a2_m2_65_95_008_sol1` from Track A2, which already had `fb3=1`, `apo_pLDDT=88.0`, `sushi4_bsa=1,003 A^2`, `a2_ip=0.24`).

### Step A-v2a — Direct `arm2_n624_a3g3f` + Lazy `homodimer` Hot-JAX `af3_hall` (~20 min)
- **Two Independent Parent Backbones (`unique_backbones = 2`, `2 × 25` steps):**
  1. **Traj 1 (`a1v2_s01_035_sol2`, BB `s01_m2_s345_035`, `seed=31`):** Start from Track A1's evolved `a1_s01_035_sol2` best sequence (`66 aa`, `0/0/0`, `sushi4_ipTM=0.67`, `0` clash, `ReGlyco=0.984`, loaded from `a1/m2_a1_summary.tsv`).
  2. **Traj 2 (`a2v2_cav1_seed2`, distinct Cavity-1 BB from Step A-v2b, `seed=32`):** Start from top Step A-v2b sequence (`62–82 aa`, `0/0/0`; fallback `a2_m2_65_95_008_sol1`).
- **Exact Two-State `af3_hall` Config:**
  - **State 1 (`arm2_glyco`, `weight: 1.0`, `lazy: false`):** Chain `A` = `arm2` (`215 aa`, MSA from `DEFAULT_ARM2_MSA_JSON`), Chain `B` = mutable M2 (`protomer: "B"`), covalent `A3G3F` at `A:189` (`N624`).
    - `losses: "protein_iptm,ipsae_min,sushi4_contact_loss,arm2_ctld_pen,glycan_avoid,plddt,ctld_clash,rg,solubility"`
    - `loss_weights: "2.2,1.2,1.2,1.5,0.6,0.4,0.3,0.3,0.4"`
  - **State 2 (`homodimer`, `weight: -0.35`, `lazy: true`, `lazy_bare_interval: 4`):** Chain `A` (`mutable: true`, `protomer: "B"`) + Chain `B` (`mutable: true`, `protomer: "B"`), `losses: "iptm"`, `loss_weights: "1.0"`.
  - **Scoped Geometry & Whole-Enzyme Guards:** `sushi4_res_range: [139, 201]`, `ctld_res_range: [1, 138]`, `ctld_clash_ref_cif: full_bare_model.cif`, `ctld_s4_ref_range: [549, 611]`, `ctld_pred_s4_range: [139, 201]`, `ctld_hv_cutoff: 3.0`, `ctld_ca_cutoff: 4.0`, `solubility_sasa_context: "monomer"`, `solubility_target_pct: 10`, top-level `solubility_log: true`.
  - **MCMC Schedule:** `steps: 25`, `proposals_per_step: 1`, `num_recycles: 3`, `num_diffusion_samples: 1`, `buckets: [256, 384, 512]`, `T_init: 0.035`, `half_life: 15.0`, `mutation_rate: "3-1"`, `mutation_method: blosum`, `mask_mode: all`, `exclude_aa: "CP"`, `forbid_sequon: true`, `save_trajectory: accepted`.
  - **Step-25 Continuation / Circuit Breaker:** If a trajectory hits `arm2_binder_vs_target_iptm >= 0.45`, `m2_sushi4_c45 >= 15`, `fusion_ctld_c45 == 0`, and `full_bare_clash_3A <= 2` by step `25` without yet reaching `0.70`, resume that trajectory only via `state.json` to `steps: 45` (`+8 min`). If `0/2` reach `arm2_binder_vs_target_iptm >= 0.35` with `fusion_ctld_c45 == 0` by step `25`, **STOP** (`ROUND_FAILED`) and escalate to human before spending more GPU.
- **Post-MCMC Orthogonal Verification & Mandatory Controls (~4 min + ~20 s CPU `ReGlyco`):**
  - Evaluate each trajectory's `best_clean` sequence on: `Sushi4` bare (`1..63`), `arm2_n624_a3g3f` (3-seed on passers), `apo` monomer, `homodimer`, `full_bare_model.cif` clash, `sushi4_bsa_total`, globularity, and CPU `ReGlyco` (`N624` + `N523`).
  - Include **2 matched interface-scrambled negative controls** (`a1v2_s01_035_r5_ctl`, `a2v2_cav1_r5_ctl`, `is_ctl=1`, `0/0/0`): both MUST fail (`sushi4_ipTM < 0.35`, `arm2_binder_vs_target_iptm < 0.35`).

---

## 5. `argon_audit.py --check-round` Pass Criteria (`--profile m2_anchor`)

Command:
```bash
python3 agents/argon-reviewer/tools/argon_audit.py \
  --check-round <m2_v2_promoted.tsv> --profile m2_anchor --min-pass-count 2 \
  --check-sequences <m2_v2_promoted.tsv> --name-col design_id --forbid-sequon
```

- **Hard Per-Candidate Gates (ALL mandatory):**
  - `sushi4_ipTM >= 0.70`, `arm2_binder_vs_target_iptm >= 0.70`, `sushi4_ipSAE >= 0.35`,
  - `m2_sushi4_c45 >= 15`, `fusion_ctld_c45 == 0`, `full_bare_clash_3A == 0`, `sushi4_bsa_total >= 1,100 A^2` *(diagnostic `>= 900 A^2` acceptable if `arm2_ipTM >= 0.75` and `ipSAE >= 0.45`)*,
  - `binder_pLDDT >= 80.0`, `apo_pLDDT >= 75.0`, `apo_monomer_ok == 1`, `homodimer_ipTM < 0.25`,
  - `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`),
  - `reglyco_n624_accept >= 0.80`, `reglyco_n523_accept >= 0.90`, `d_term_glycent <= 28.0 A`, `cys_cnt == pro_cnt == sequon_cnt == 0`.
- **Round-Level Promotion Gate:**
  - Promoted table (`>= 2` passing candidates across **`>= 2` unique `parent_backbone_id`s** + both `r5_ctl` controls) MUST exit **`0` (`ACCEPTED`)** on BOTH `--check-round` and `--check-sequences --forbid-sequon`.
  - **Stop Boundary:** Report Track A-v2 + Track B dry-run results together before any Colab Wave 3 resume, attenuation ladder, or ternary fusion batch.
