# Wave 10 M1 & M2 Recovery Specification (Small-Round Dry Runs on `work`)

**Author:** Platinum (`Pt`, Protein Design Scientific Director) | **Date:** `2026-11-27` | **Campaign:** `N624-G01` (Factor C `P28175`, Stage 2 Heterobivalent)
**Execution Host:** `work` (A100-80GB, `ALLOW_COEXIST_MD=1`; check `nvidia-smi` before launch) | **Scope:** Two small-round falsifiable recovery dry runs (`Track A: M2` and `Track B: M1`), gated by `argon_audit.py --check-round` before any Colab scaling, attenuation ladder, or ternary linking.
**Guardrails:** Stage-1 `N624-B02` remains **FROZEN**. All *de novo* sequences enforce **`0 Cys / 0 Pro / 0 N-X-S/T sequon`**. `WT_LECTIN-Gal3C-C173S` (`0 Cys`, `9 Pro`) is strictly segregated under `WT_LECTIN-*`. All temp files stay under `<DATA_ROOT>/tmp`.

---

## 0. Mandatory Pre-Launch Code Fixes (Surgical, ~45 Lines Total for `Neon`)

Before launching either dry run, `Neon` must land three small, unit-tested fixes (zero regressions on existing `pytest`):

1. **Fix `1/13` `chain_iptm[1]` Dilution Bug in M2 Scorer (`scripts/design/n624_wave10_dryrun.py:1304`):**
   - **Bug:** `compute_m2_af3_metrics()` reads `summary["chain_iptm"][1]`, which averages binder chain `B` against ALL 13 other chains (`A` + 12 sugar chains `C..N`) on `arm2_n624_a3g3f`, diluting protein-binding `ipTM` by `~1/13`.
   - **Fix:** Use `summary["chain_pair_iptm"][1][0]` when `chain_pair_iptm` is present (identical to `chain_iptm[1]` on 2-chain bare `Sushi4`, undiluted binder-vs-protein `ipTM` on 14-chain `arm2_n624_a3g3f`), matching `n624_glyco_bench.py:2154`.
2. **Expose Chain-Pair `protein_iptm` & `glycan_iptm` in `af3_hall` (`scripts/hallucination/af3_hall/scoring.py` & `config.py`, ~30 lines):**
   - **What ALREADY exists in `af3_hall` (reuse directly — do NOT rewrite):**
     - Multistate `glyco` + lazy `bare` negative state (`config.py:465–553`, `lazy_bare_interval`),
     - `ipsae_glycan_min` (`scoring.py:165–175, 695`), `glycan_contacts_45`, `hbonds_glycan`, `nonstem_sugars_hit`, `ch_pi_contacts`, `glyco_stereo_ok`,
     - `sushi4_contacts` + `w_excess_sushi4` + `sushi4_max_contacts` (`scoring.py:348, 594`),
     - **Whole-enzyme `994-aa` `full_bare` clash repulsion:** `load_ctld_clash_ref()` (`structure.py:937–978`) ALREADY supports `full_bare_model.cif` (`ctld_s4_ref_range: [549, 611]`, `ctld_pred_s4_range: [1, 63]`, `ctld_hv_cutoff: 3.0`), penalizing binder clashes against ALL 931 non-Sushi4 Factor C residues (Sushi1–3 + CTLD + Sushi5 + SP) with zero code changes,
     - `solubility` loss v2 (`solubility.py`, 613-monomer natural ruler, `solubility_sasa_context: monomer`),
     - `mask_mode: surface` + `mask_exclude` (`mcmc.py:215–305`), `carb_blosum` proposals (`proposals.py:24–38`), and `rg` loss (`scoring.py:258`, where `rg_ratio = rg_norm / 2.2`, so `rg_norm <= 2.70` $\iff$ `rg_ratio <= 1.227`).
   - **Minimal missing hook (~30 lines):**
     - In `scoring.py:extract_state_context()`, extract from `pred.summary["chain_pair_iptm"]`:
       - `protein_iptm = float(pair[mut_idx][partner_idx])` (fallback `iptm_val`),
       - `glycan_iptm = max(float(pair[mut_idx][j]) for j in glycan_chain_indices)` (fallback `0.0`),
       - `glycan_iptm_mean = mean(...)` (fallback `0.0`).
     - Register three per-state losses in `LOSS_REGISTRY`:
       - `protein_iptm` $\to 1.0 - \text{ctx}[\text{"protein\_iptm"}]$ (undiluted M2 objective on `Sushi4+A3G3F`),
       - `glycan_iptm` $\to 1.0 - \text{ctx}[\text{"glycan\_iptm"}]$ (undiluted M1 glycan objective on `Sushi4+A3G3F`),
       - `ipsae_glycan_min` $\to 1.0 - \text{ctx}[\text{"ipsae\_glycan\_min"}]$.
     - Add three opt-in zero-default weights to `config.py:DEFAULTS` & `scoring.py:compute_objective_J` (default `0.0`, zero regression):
       - `w_glycan_iptm: 0.0` (`+ w_glycan_iptm * glycan_iptm`),
       - `w_ipsae_glycan: 0.0` (`+ w_ipsae_glycan * ipsae_glycan_min`),
       - `w_protein_iptm_pen: 0.0` (`- w_protein_iptm_pen * max(0.0, protein_iptm - float(cfg.get("protein_iptm_floor", 0.15)))`).
     - Log `glycan_iptm` and `protein_iptm` in `mcmc.py:_EXTRA_LOG_KEYS`.
3. **Fix Multi-Chain PDB Export & Add `sushi4_bsa` Gate for Track A2 (`scripts/colab/colab_m2_worker.py` & `colab_common.py`):**
   - Replace `_write_clean_m2_pdb()` single-chain `A` concatenation (which stitches 10 non-contiguous Sushi3–4–5 segments into fake `1..N` covalent jumps that corrupt SolubleMPNN) with a multi-chain writer splitting contiguous `resnum` runs (`r[i+1] == r[i] + 1`) into distinct PDB chains (`A, C, D, E, ...`, reserving `B` for binder) separated by `TER`.
   - Add `compute_sushi4_bsa(holo_atoms, s4_range=(549, 611))`: Shrake-Rupley total buried surface area $\Delta\text{SASA}_{\text{S4}} = \text{SASA}(\text{S4}) + \text{SASA}(\text{B}) - \text{SASA}(\text{S4+B})$ strictly on Sushi4 (`549..611`) vs binder (`B`), gating **`sushi4_bsa_total >= 1,100 A^2`** (`>= 550 A^2` per side, matching Overath 2025 `min ΔSASA = 1,223 A^2`).

---

## 1. Track A — M2 Recovery (`Sushi4` Anchor)

### Root-Cause Diagnosis (`0/14` M2 Leads Reached `sushi4_ipTM >= 0.70`)
1. `m2_sushi345_glycore_open_crop` used `45–75 aa` (`prep_m2_sushi345_crop.py:588–589`), yielding undersized `49–55 aa` helical rods (`s02_033` `49 aa`, `s01_044` `52 aa`) below the `~1,100–1,223 A^2` BSA threshold required for stable de novo binding.
2. `_write_clean_m2_pdb` concatenated 10 disjoint target segments into one sequential Chain `A`, corrupting SolubleMPNN target-context encoding.
3. Only the larger `66-aa` backbone `s01_m2_s345_035` (`sol1`/`sol2`) formed a genuine `Sushi4` interface (`sushi4_ipTM = 0.49/0.48`, `pLDDT = 87.5`, `sol2` = `33` Sushi4 contacts, `0` CTLD contacts), with `11` mild `full_bare` clashes (Sushi3/5 periphery) still to resolve.

### Track A1 — Fast Hot-JAX `af3_hall` Refinement from `s01_m2_s345_035` (`66 aa`)

- **Falsifiable Hypothesis:** Starting from `s01_m2_s345_035_sol2` (and `sol1`), in-loop Hot-JAX `af3_hall` directly on **`Sushi4 (549..632, 84 aa) + covalent N624 A3G3F (12 sugars)`** with undiluted `protein_iptm` (`chain_pair_iptm[1][0]`), `full_bare_model.cif` clash repulsion, `rg`, and `solubility` loss v2 will raise `sushi4_ipTM` from `0.48 -> >= 0.70`, raise `arm2_binder_vs_target_iptm >= 0.70`, and eliminate `full_bare_clash_3A` from `11 -> 0` while preserving `ReGlyco N624 >= 0.80` (because `A3G3F` occupies the `N624` cone in-loop).
- **Why `Sushi4 (549..632, 84 aa) + N624 A3G3F` instead of bare `Sushi4` or full `arm2`:**
  - Total tokens = `84 + 66 + 146 = 296 <= 384` (bucket `384`, `~12 s/step` on A100-80GB — `2.5x` faster than `arm2_n624_a3g3f` at `427` tokens / bucket `512`).
  - Physically includes both the `612..632` Sushi4–Sushi5 linker neck AND the 12-sugar covalent `N624 A3G3F` glycan, preventing drift into the `N624` glycan cone (bare `Sushi4` allows drift onto bare `N624`, breaking `ReGlyco`).
  - `ctld_clash_ref_cif: full_bare_model.cif` (`ctld_s4_ref_range: [549, 611]`, `ctld_pred_s4_range: [1, 63]`, `ctld_hv_cutoff: 3.0`) simultaneously enforces `0` clashes against Sushi3, CTLD, Sushi5, and SP.
- **Exact Starting Sequences (`66 aa`, verified `0 Cys / 0 Pro / 0 sequon`, `best_fusion_term = N`, `d_term_glycent = 24.15 A`):**
  - **Seed A1-a (Primary):** `s01_m2_s345_035_sol2`
    `SFEEILEEAKERLEKLLKDEKSKSEEEVENIVDQVMWEVEQEHTLSEEQREELRRELREHARKLLE`
  - **Seed A1-b (Replicate / Trajectory Check):** `s01_m2_s345_035_sol1`
    `RFEEILREAEERLRRLFEEEKLESEEEAEGLVDQVLWEVEQEHELSEEQREELRERLLEFARELLE`
- **Exact `af3_hall` Config (`2` trajectories × `50` steps):**
  - **State (`1` state, `weight: 1.0`):** Chain `A` = `full_bare[549..632]` (`84 aa`, `mutable: false`, MSA cropped from `<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_data.json`), Chain `B` = `s01_035` (`66 aa`, `mutable: true`), covalent glycan `A3G3F` anchored at `A:51` (`NGT`, mature `599` = UniProt `N624`).
  - **Losses (`losses` / `loss_weights`):**
    `losses: "protein_iptm,ipsae_min,plddt,ctld_clash,rg,solubility"`
    `loss_weights: "2.0,1.0,0.4,0.25,0.3,0.4"`
    - `ctld_clash_ref_cif`: `<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif` (`ctld_s4_ref_range: [549, 611]`, `ctld_pred_s4_range: [1, 63]`, `ctld_hv_cutoff: 3.0`, `ctld_ca_cutoff: 4.0`).
    - `solubility_sasa_context: "monomer"`, `solubility_target_pct: 10`, all driver/guard weights `1.0`.
  - **MCMC Schedule:** `steps: 50`, `proposals_per_step: 1`, `num_recycles: 3`, `num_diffusion_samples: 1`, `buckets: [256, 384, 512]`, `T_init: 0.03`, `half_life: 25.0`, `temp_schedule: exp`, `mutation_rate: "3-1"`, `mutation_method: blosum`, `mask_mode: all`, `exclude_aa: "CP"`, `forbid_sequon: true`, `save_trajectory: accepted`. Seeds: `11` (`sol2`), `12` (`sol1`).
- **Compute Budget (~23 min total on A100-80GB):** `2 × 50 steps × ~12 s = ~20 min` MCMC + `~3 min` post-run orthogonal validation (`Sushi4` bare `1..63`, `arm2_n624_a3g3f` with fixed `chain_pair_iptm[1][0]`, `apo` monomer, `homodimer`, `full_bare` clash, CPU `ReGlyco` `N624`/`N523`, plus `1` interface-scrambled negative control `s01_035_r5_ctl` with `is_ctl=1`).
- **Downstream Pass Gates (Per Candidate):**
  - `sushi4_ipTM >= 0.70`, `arm2_binder_vs_target_iptm >= 0.70` (strictly dominates `argon_audit` `0.65`), `sushi4_ipSAE >= 0.35`, `binder_pLDDT >= 80.0`, `apo_pLDDT >= 75.0`, `apo_monomer_ok == 1`, `homodimer_ipTM < 0.25`,
  - `m2_sushi4_c45 >= 15`, `fusion_ctld_c45 == 0`, `full_bare_clash_3A == 0`,
  - `reglyco_n624_accept >= 0.80` (and `reglyco_n523_accept >= 0.90`),
  - `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`),
  - `d_term_glycent <= 28.0 A` (`<= 20 A` preferred), `cys_cnt == 0`, `pro_cnt == 0`, `sequon_cnt == 0`.
- **Pseudoreplication Guard:** A1 explores `1` parent backbone (`s01_m2_s345_035`). Export at most top `2` variants from A1 alone (so `argon_audit.py` does not flag `BACKBONE_PSEUDOREPLICATION`), and **MUST combine with Track A2 (`>= 1` distinct passing `parent_backbone_id`) before Colab scaling or 5-rung attenuation.**

### Track A2 — Backbone Diversity Check (Tiny Local RFD4 `65–95 aa` M2 Dry Run on `work`)

- **Falsifiable Hypothesis:** Raising `m2_sushi345_glycore_open_crop` binder length from `45–75 aa` to **`65–95 aa`**, fixing multi-chain PDB export for SolubleMPNN, and gating **`sushi4_bsa_total >= 1,100 A^2`** pre-MPNN will produce `>= 2` distinct globular (`rg_norm <= 2.70`) M2 backbones passing `sushi4_ipTM >= 0.70`, `arm2_binder_vs_target_iptm >= 0.70`, `full_bare_clash_3A == 0`, and `ReGlyco N624 >= 0.80` without needing Colab first.
- **Exact Crop & RFD4 Config:**
  - Rebuild crop with `prep_m2_sushi345_crop.py --open-patch --open-seg-min 65 --open-seg-max 95` (`m2_sushi345_glycore_open_crop_65_95.cif`, open hotspots `full_bare 592,593,594,605,607,608` = UniProt `GLU617,THR618,VAL619,PRO630,PRO632,ARG633`, `4`-sugar `N624` core `C..F`, `max_total_tokens <= 220 + 49 + 95 = 364 <= 384`).
  - RFD4-Proteina v0.0.3: `num_replicates=24`, `batch_size=2`, `seed=3001`, `recycle_strategy=thinking_medium`, `compile_lengths=null`, `~metrics` (ignore `ppi.pass`, bug `#59`).
- **Pre-MPNN Filters:** `globularity_ok == 1` (`rg_norm <= 2.70`, `n_ss_segments >= 2`, `max_single_helix_frac <= 0.55`), **`sushi4_bsa_total >= 1,100 A^2`**, `full_bare_clash_25A == 0` & `full_bare_clash_3A <= 2`, `a3g3f_glycan_clash_3A == 0`, `min_dist_n624_nd2 >= 8.0 A`, `directed_term_ok == 1` (`d_term_glycent <= 28.0 A`, `term_rasa >= 0.40`).
- **Inverse Folding:** Multi-chain-fixed SolubleMPNN (`solublempnn_v_48_020.pt`, `--temperature 0.15`, `--omit_AA CP`, `--bias_AA "C:-100,P:-100,A:-0.5"`, `8` samples -> top `2` unique `0/0/0` + `ala_frac <= 0.25` per backbone) on top `<= 6` distinct passing backbones (`<= 12` sequences).
- **AF3 + ReGlyco Validation & Controls:** Hot-JAX AF3 on `Sushi4` bare, `arm2_n624_a3g3f` (fixed `chain_pair_iptm[1][0]`), `apo`, plus `homodimer` & CPU `ReGlyco` on hits (`sushi4_ipTM >= 0.65`), plus `1` scrambled negative control (`m2_a2_r5_ctl`, `is_ctl=1`).
- **Compute Budget (~17 min total on A100-80GB):** `24` RFD4 backbones (`~7 min`) + multi-chain SolubleMPNN (`~1 min`) + AF3 + CPU `ReGlyco` (`~9 min`).
- **Track A `argon_audit.py --check-round` Pass Criteria:**
  - Command: `python3 agents/argon-reviewer/tools/argon_audit.py --check-round <m2_round_summary.tsv> --profile m2_anchor --min-pass-count 2 --check-sequences <m2_round_summary.tsv> --name-col design_id --forbid-sequon`
  - **Raw screening table:** Must NOT exit `3` (`ASSAY_INVALID`: `r5_ctl` must have `sushi4_ipTM < 0.35`) and must NOT exit `2` (`ROUND_FAILED`: `>= 2` passing candidates across **`>= 2` unique `parent_backbone_id`s**, `<= 50%` rod/fold failure).
  - **Promoted shortlist TSV (winners + controls):** MUST exit **`0` (`ACCEPTED`)** on BOTH `--check-round` and `--check-sequences --forbid-sequon` (requiring `full_bare_clash_3A == 0`, `fusion_ctld_c45 == 0`, `sushi4_ipTM >= 0.70`, `arm2_binder_vs_target_iptm >= 0.70`, `m2_sushi4_c45 >= 15`, `rg_norm <= 2.70`, `globularity_ok == 1`, `apo_pLDDT >= 75.0`, `unique_backbones >= 2`).

---

## 2. Track B — Standalone M1 Whole-Enzyme Glycan Retention (`Sushi4 + N624 A3G3F`)

### Root-Cause Diagnosis (`0/4` De Novo M1 Held Glycan vs `WT_Gal3C_C173S` `0.850`)

Observed directly in `glyco_binders/results/wave10_m1_whole_enzyme/{af3_summary,mapped_summary}.tsv` and `wave10_m1v3_pilot/m1v2_polished_3seed_ntf2.tsv`:

| Binder | Free-Sugar `pos_ipTM` / `ipSAE` | `Sushi4+A3G3F` `glyco_ipTM` | `m1_n624_gly_c45` | `m1_sushi4_c45` | `full_bare_clash_3A` | Failure / Success Mechanism |
|---|---|---|---|---|---|---|
| `WT_Gal3C_C173S` (+real MSA) | `0.57` / — | **`0.8500`** (`0.4500` on `full994`) | **`35`** (`10` H-bonds) | **`0`** | **`0`** | Deeply conserved β-Gal groove (`W181` CH-π, `R186`/`H158`/`N174` H-bonds) + hydrophilic non-sticky exterior (`protein_ipTM=0.11`). |
| `ntf2_04_v2pol` (`122 aa`) | `0.673` / `0.040` | `0.0600` (`0.0200` on `full994`) | `0` | **`44`** (`53` other on `full994`) | `5` (`65` rigid graft) | Trained only on isolated 3-sugar ligand; sticky exterior + weak `ipSAE=0.04` + `stem_clash=3` loses to Sushi4 protein docking. |
| `ntf2_04_p3` (`122 aa`) | `0.710` / — | `0.0800` | `4` | **`46`** | `18` (`21` rigid graft) | Best de novo pocket (`f_bur_gal=1.00`, `28` H-bonds), still pulled onto Sushi4 protein surface (`46` contacts). |
| `m1v3_ross07` (`134 aa`) | `0.720` / — | `0.0700` | `0` | **`72`** | `3953` | Rossmann shallow cleft collapses onto Sushi4 protein (`72` contacts); already dropped per 2026-11-27 decision. |

**Three Coupled Causes:**
1. **Protein-Surface Drift Trap:** Zero negative selection against `Sushi4` during RFD4/LigandMPNN/polish left hydrophobic/electrostatic patches on the de novo exterior that AF3 pairs favorably with `Sushi4` (`44–72` contacts), outcompeting a flexible single-sequence glycan pocket.
2. **Low Free-Sugar Pocket Fidelity (`ipSAE = 0.04–0.18`) & Stem Over-Closure:** Optimizing on an untethered 3-sugar crop closed the reducing-end entrance (`stem_clash_3A = 3` on `ntf2_04_v2pol`, `arm2_graft_clash_3A = 9–399`), raising the barrier to threading onto intact covalent 12-sugar `A3G3F`.
3. **Lack of Context-Aware Objective:** Existing `af3_hall` `glyco_delta` used `chain_iptm[1]` (averaged over `A + 12` sugars) and `ipsae_min` (binder vs `A + glycans`), not `glycan_iptm` (`max(chain_pair_iptm[1][2:])`) minus `protein_iptm` (`chain_pair_iptm[1][0]`).

### Context-Aware / Negative-Decoy `af3_hall` Dry Run Design

- **Falsifiable Hypotheses (2×2 A/B Matrix Across `2` Independent `cath_3_10_450` NTF2 Backbones):**
  - **Arm B1 (Pocket-Protected Exterior De-Sticking, `mask_mode: surface` + `mask_exclude: <free-holo 5A pocket>`):** Tests whether `ntf2_04_p3` and `ntf2_05_p3` ALREADY have functional pockets and only need exterior de-sticking + `solubility` v2 to snap back onto `N624 A3G3F`.
  - **Arm B2 (Joint Pocket + Surface Evolution, `mask_mode: all`, `mutation_method: carb_blosum`):** Tests whether the pocket AND exterior must co-evolve directly on covalent `Sushi4 (549..632) + N624 A3G3F` to overcome stem sterics and achieve `glyco_ipTM >= 0.40`.
- **Exact Starting Seeds (`2` Distinct `parent_backbone_id`s, verified `0 Cys / 0 Pro / 0 sequon`, pre-v2pol because pre-polish retained far superior free-sugar pockets):**
  1. **`ntf2_04_p3`** (`m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03`, BB `m1v2_opt1a_ctx_cath_3_10_450_06`, `122 aa`, free-sugar `pos_ipTM=0.71`, `f_bur_gal=1.00`, `28` H-bonds, already had `4` glycan contacts on `Sushi4+A3G3F`):
     `TYTEEQIQQALTRVFNDADFVAEATAIGAAVSGHTYTDASWTDVEVKRIGKGKFEVTYTSSGVEDGVAYTRKQTFLVEVNENGEVTAYKQLGTSYTADQKATREAQNKALLNKYLQKALAAL`
  2. **`ntf2_05_p3`** (`m1v3_opt1a_v3_cath_3_10_450_11_lmpnn09`, BB `m1v3_opt1a_v3_cath_3_10_450_11`, `119 aa`, free-sugar `pos_ipTM=0.81`, `f_bur_gal=0.9693`, `24` H-bonds):
     `SAATEALAKKVLAEYLKKQKNQDTTGSTQSGTLDAAGDTQDSETTVTVDGKDYTVVTHTERLDDGTLRTVGEIRDADGRVIARYEVTIDEVLWQRMYNGDDAAYATVLKTYEDALEIVS`
  - *(For Arm B1, extract 1-based `mask_exclude` programmatically as all binder residues within `5.0 A` heavy-atom distance of any sugar atom in each seed's free-holo AF3 CIF — `~18–24` pocket residues locked.)*
- **Exact Two-State `af3_hall` Config (`glyco` + lazy `bare` Negative Decoy):**
  - **State 1 (`glyco`, `weight: 1.0`, `349–352` tokens -> bucket `384`, `~13–14 s/step`):**
    Chain `A` = `Sushi4 (full_bare 549..632, 84 aa)` with precomputed MSA from `full_bare_data.json`; Chain `B` = mutable M1 (`119–122 aa`); covalent `A3G3F` (12 sugars, chains `C..N`) anchored at `A:51` (`NGT`).
  - **State 2 (`bare`, `weight: -1.0`, `lazy: true`, `lazy_bare_interval: 3`, `203–206` tokens -> bucket `256`, `~6.5 s/step`, amortized `~2.2 s/step`):**
    Chain `A` = unglycosylated `Sushi4 (549..632, 84 aa)` (same MSA); Chain `B` = mutable M1 (`119–122 aa`).
  - **Exact Loss Composition (`losses: "glyco_delta,solubility"`, `loss_weights: "1.0,0.45"`):**
    Inside `glyco_delta` (`compute_objective_J`, maximizing $J$, minimizing $-J$):
    - **Glycan engagement (primary):** `w_glycan_iptm: 2.0`, `w_ipsae_glycan: 1.0`, `w_glycan_contacts: 0.60`, `w4_hbonds_glycan: 0.05`, `w_nonstem_sugars: 0.30`, `w_ch_pi: 0.15`,
    - **Explicit protein-drift & bare-decoy suppression:** `w_protein_iptm_pen: 1.5` (`protein_iptm_floor: 0.15`), `w_excess_sushi4: 0.04`, `sushi4_max_contacts: 0` (penalizes EVERY Sushi4 residue contact!), `w2_delta_iptm: 0.50` (`iptm_glyco - iptm_bare`, penalizing bare Sushi4 binding), `w1_ipsae_glyco: 0.0` (disabled so `ipsae_min` never rewards binder-to-Sushi4 contacts!), `w3_delta_ipsae: 0.0`,
    - **Fold, globularity & whole-enzyme steric hygiene:** `w_binder_plddt: 0.40`, `w_stereo_penalty: 1.0`, `w_rg_penalty: 0.30`, `w5_rmsd_core: 0.0` (do NOT anchor to step-0 Sushi4-drifted pose!), `ctld_clash_ref_cif: full_bare_model.cif` (`ctld_s4_ref_range: [549, 611]`, `ctld_pred_s4_range: [1, 63]`, `ctld_hv_cutoff: 3.0`, `ctld_clash_weight: 0.05`),
    - **Solubility loss v2:** `solubility_sasa_context: "monomer"`, `solubility_target_pct: 10`, all driver/guard weights `1.0`.
  - **MCMC Schedule:** `steps: 25` per trajectory (`4` trajectories: `B1_ntf2_04_surf` seed `21`, `B1_ntf2_05_surf` seed `22`, `B2_ntf2_04_full` seed `23`, `B2_ntf2_05_full` seed `24`), `proposals_per_step: 1`, `num_recycles: 3`, `num_diffusion_samples: 1`, `T_init: 0.04`, `half_life: 15.0`, `mutation_rate: "4-1"`, `mutation_method: carb_blosum` (Arm B2) / `blosum` (Arm B1), `wf_cap_frac: 0.12`, `exclude_aa: "CP"`, `forbid_sequon: true`, `save_trajectory: accepted`.
  - **Continuation / Circuit-Breaker Rule at Step 25:** If any trajectory reaches `glyco_ipTM >= 0.25` and `m1_n624_gly_c45 >= 10` at step 25 without yet crossing `0.40`, resume that trajectory only to `steps: 60` via `state.json` (`+9 min`). If `0/4` trajectories reach `glyco_ipTM >= 0.20` and `m1_n624_gly_c45 >= 8` by step 25, **STOP** (`ROUND_FAILED`) — do NOT scale `af3_hall` on free-sugar NTF2 seeds; pivot to RFD4-on-`Sushi4+A3G3F` or `WT_LECTIN-Gal3C-C173S` heterobivalent fast-track.
- **Mandatory Assay Controls (Folded in the Same Round Summary TSV):**
  1. **Positive Control:** `WT_LECTIN-Gal3C-C173S` (`138 aa`, real MSA from `<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1_whole_enzyme/wt_gal3c_c173s_data.json`) on `Sushi4+N624 A3G3F` -> MUST pass `glyco_ipTM >= 0.40` (expected `~0.85`), `binder_pLDDT >= 70.0` (expected `~90.4`), `m1_n624_gly_c45 >= 15` (expected `35`), `m1_sushi4_c45 == 0`.
  2. **Negative Control 1 (Pocket-Dead Lectin):** `WT_LECTIN-Gal3C-C173S-R186S` (`is_ctl=1`; patch ONLY query row 0 pos `73` `R->S` in `wt_gal3c_c173s_data.json` with `templates=[]` so `extract_msa_fields` succeeds without WT-template bias) on `Sushi4+N624 A3G3F` -> MUST fail (`glyco_ipTM < 0.35`, `binds_glyco_ok == 0`).
  3. **Negative Control 2 (De Novo Scrambled):** `ntf2_04_scrambled_ctl` (`122 aa`, composition-matched interface-scrambled `ntf2_04_p3`, `0/0/0` hygiene, `is_ctl=1`) on `Sushi4+N624 A3G3F` -> MUST fail (`glyco_ipTM < 0.35`, `binds_glyco_ok == 0`).
- **Compute Budget (~30 min total on A100-80GB):** `4 × 25 steps × ~16 s = ~26.7 min` MCMC + `~3 min` controls + `bare_sushi4` & `apo` verification (`+ ~3 min` `full994_a3g3f` co-fold on any candidate that passes `Sushi4+A3G3F`).
- **Track B `argon_audit.py --check-round` Pass Criteria:**
  - Command: `python3 agents/argon-reviewer/tools/argon_audit.py --check-round <m1_recovery_summary.tsv> --profile whole_enzyme_check --min-pass-count 1 --check-sequences <m1_recovery_denovo_only.tsv> --name-col design_id --forbid-sequon` *(exclude `WT_LECTIN-*` Proline-waived rows from `--check-sequences`, keep them in `--check-round`)*.
  - **Hard Gates per Passing De Novo Candidate:**
    - `binds_glyco_ok == 1` (`glyco_ipTM >= 0.40` AND `m1_n624_gly_c45 >= 15`),
    - `m1_n624_hbonds >= 6`, `m1_sushi4_c45 <= 5` (target `0`), `protein_ipTM <= 0.20`,
    - `bare_sushi4_ipTM < 0.25` AND `glyco_ipTM - bare_sushi4_ipTM >= +0.25`,
    - `full_bare_clash_3A == 0`, `binder_pLDDT >= 75.0`, `apo_pLDDT >= 75.0`, `apo_monomer_ok == 1`, `rg_norm <= 2.70`, `0 Cys / 0 Pro / 0 sequon`.
  - **Promotion to `full994_a3g3f` & Scaling:** Raw TSV must NOT return exit `3` (`ASSAY_INVALID`) or `2` (`ROUND_FAILED`); promoted winner TSV (+ controls) MUST return exit **`0` (`ACCEPTED`)** and pass `full994_a3g3f` (`glyco_ipTM >= 0.35`, `m1_n624_gly_c45 >= 15`, `m1_other_prot_c45 <= 10`, `full_bare_clash_3A == 0`) before linking or scaling.

---

## 3. Recommended Execution Order & Decision Table

**Default Pick (Recommended): `Order 1 — Fix -> Track A1 -> Track A2 -> Track B` (Total ~70 min on `work`).**

| Option | Sequence | Scientific Pro / Con | Efficiency Pro / Con | Verdict |
|---|---|---|---|---|
| **Order 1 (DEFAULT PICK)** | `Pre-fix (10 min)` $\to$ `A1 (23 min)` $\to$ `A2 (17 min)` $\to$ `B (30 min)` | **Pro:** Unblocks the highest-probability wet-lab path FIRST — `WT_LECTIN-Gal3C-C173S` ALREADY passes standalone M1 whole-enzyme (`0.850` on `Sushi4+A3G3F`, `0.450` on `full994`), so recovering `>= 2` diverse M2 anchors (`A1+A2`) immediately unlocks Batch-1 `WT_Gal3C–[L6/L8]–M2` heterobivalent fusions even if de novo M1 (`B`) requires a second iteration. **Con:** Delays de novo M1 verdict by ~40 min. | **Pro:** Reuses the exact `chain_pair_iptm` fix across `A1`, `A2`, and `B`; validates `af3_hall` + `full_bare` clash hook on the easier 296-token M2 problem (`A1`) before spending 30 min on harder 2-state M1 (`B`); CPU `ReGlyco` for `A1` overlaps GPU `A2`. **Con:** Serializes `A1/A2` before `B` on 1 GPU. | **DEFAULT** |
| **Order 2** | `Pre-fix` $\to$ `B (30 min)` $\to$ `A1 (23 min)` $\to$ `A2 (17 min)` | **Pro:** Answers the hardest scientific question (de novo M1 whole-enzyme retention) earliest. **Con:** If `B` fails (`0/4`), we still lack M2 anchors needed for the `WT_Gal3C` Batch-1 fusion track. | **Pro:** Tests the 2-state `glyco_delta` extension immediately. **Con:** Higher risk of debugging two-state M1 MCMC before validating the 1-state `chain_pair_iptm` hook on `A1`. | Fallback |
| **Order 3** | `A1` on bare `Sushi4` (zero code changes) first | **Pro:** Zero `af3_hall` edits required to start. **Con:** **Rejected** — bare `Sushi4` omits `A3G3F`, allowing M2 to drift over `N624` and fail `ReGlyco >= 0.80`; also still requires the `n624_wave10_dryrun.py:1304` fix before scoring `arm2_n624_a3g3f`. | **Pro:** Saves ~15 min coding upfront. **Con:** High risk of wasted GPU round if M2 covers `N624`. | Reject |

### Hard Stop Boundary After Dry Runs
- Stop immediately after `A1`, `A2`, and `B` complete and pass/fail `argon_audit.py --check-round`.
- **Do NOT** resume Colab Wave 3, touch `.done_colab_merged`, launch Phase-2 scaling, or run 5-rung attenuation ladders until `Argon` confirms `ACCEPTED` on the dry-run summary tables and the user signs off on scaling.
