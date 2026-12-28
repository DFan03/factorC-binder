# Wave 10 Track B (M1 Recovery) Diagnosis & Next-Step Engineering Decision Memo

**Author:** Platinum (`Pt`, Protein Design Scientific Director) | **Date:** `2026-11-27` | **Campaign:** `N624-G01` (Factor C `P28175`)
**Source Data:** `glyco_binders/results/wave10_recovery_dryrun/b/m1_b_summary.tsv`, `glyco_binders/results/wave10_recovery_dryrun/logs/audit_m1_b.json` (`verdict: ASSAY_INVALID`, exit `3`).
**Hard Guardrails:** Stage-1 `N624-B02` untouched; all *de novo* constructs enforce `0 Cys / 0 Pro / 0 N-X-S/T sequon`; `WT_LECTIN-*` Proline waiver segregated; all temps under `<DATA_ROOT>/tmp`.

---

## 1. Observed Track B Outcomes (`4 x 25` Steps + 3 Controls, `1,794 s`)

| Row (`design_id`) | Role | MCMC Best (`seed 21–24`) | Orthogonal `seed=1` `glyco_ipTM` | `m1_n624_gly_c45` / `hb` | `m1_sushi4_c45` | `full_bare_clash_3A` | `apo_pLDDT` / `rg_norm` | Outcome |
|---|---|---|---|---|---|---|---|---|
| `B1_ntf2_04_surf` | Cand (`B1`) | `gly=0.24, gc45=36, hb=11, cl=0` | `0.0800` (`bare=0.12`) | `4` / `0` | `46` | `31` | `91.62` / `2.25` | Fail (protein drift) |
| `B1_ntf2_05_surf` | Cand (`B1`) | no gain | `0.0700` (`bare=0.19`) | `0` / `0` | `36` | `1337` | `93.49` / `2.21` | Fail (protein drift) |
| `B2_ntf2_04_full` | Cand (`B2`) | `gly=0.58, gc45=98, hb=29, ipsae=0.012, stereo=0` | `0.0800` (`bare=0.16`) | `0` / `0` | `46` | `339` | `89.61` / `2.24` | Fail (seed overfit + stereo hack) |
| `B2_ntf2_05_full` | Cand (`B2`) | no gain | `0.1100` (`bare=0.16`) | `2` / `0` | `37` | `623` | `93.55` / `2.21` | Fail (protein drift) |
| `WT_LECTIN-Gal3C-C173S` | `+ctl` (real MSA) | — | **`0.8500`** (`bare=0.12`, **`Δ=+0.73`**) | **`35` / `10`** | **`0`** | **`0`** | **`95.04` / `2.14`** | **PASS** |
| `WT_LECTIN-Gal3C-C173S-R186S` | `-ctl` (row-0 patched MSA) | — | `0.8900` (`bare=0.14`) | `35` / `12` | `0` | `0` | `94.89` / `2.14` | **Unexpected PASS (`ASSAY_INVALID`)** |
| `ntf2_04_scrambled_ctl` | `-ctl` (*de novo*) | — | `0.1400` (`bare=0.11`) | `33` / `2` | `118` | `769` | `40.14` / `3.05` | Valid reject (unfolded) |

---

## 2. Root-Cause Diagnosis

### 2.1 Why `B2_ntf2_04_full` Jumped to `0.58` on `seed=23` Yet Collapsed to `0.08` on `seed=1`
1. **Single-Seed Diffusion Reward-Hacking + Soft Stereo Penalty:** During MCMC (`seed=23`), `B2_ntf2_04_full` found a trajectory that collapsed the 12-sugar tree into an unphysical distorted geometry (**`glyco_stereo_ok = 0`**, `gc45 = 98`, `hb = 29`) while leaving interface PAE confidence near zero (**`ipsae_glycan_min = 0.012`**). Because `w_stereo_penalty = 1.0` was dwarfed by `w_glycan_iptm * 0.58 + w_glycan_contacts * 1.5 + w4 * 29 = +3.51`, MCMC willingly paid `-1.0` for broken sugar stereochemistry to harvest `+3.51` from crushed contacts. On an independent seed (`seed=1`), AF3 rejected that distorted pose and dropped `glyco_ipTM` from `0.58 -> 0.08` (`gc45: 98 -> 0`, `m1_sushi4_c45: 46`).
2. **Rigid Backbone Mismatch of Free-Sugar-Born NTF2 Scaffolds:** All 4 candidates folded cleanly as apo monomers (`apo_pLDDT = 89.6–93.6`, `apo_ca_rmsd = 0.20–0.28 A`, `rg_norm = 2.21–2.25`), proving the failure is **intermolecular pocket-to-context geometry**, not fold instability. Both `ntf2_04` and `ntf2_05` were generated on isolated 3-sugar ligands without `Sushi4` or the `A3G3F` core stem, leaving closed pocket entrances (`stem_clash = 3`, `arm2_graft_clash = 9–399`) that sequence-only mutations cannot easily remodel around tethered 12-sugar `A3G3F`.

### 2.2 Why `WT_LECTIN-Gal3C-C173S-R186S` Scored `0.89` (`ASSAY_INVALID`) & Exact Negative-Control Fix
- **Root Cause (AF3 MSA Override of Single-Point Substitutions):** Patching only query row 0 at `0-idx 73` (`R186S`) leaves hundreds of natural galectin-3 homologs in `unpairedMsa` carrying conserved `R186`, alongside all 6 other conserved β-galactoside pocket residues (`0-idx 44=H158, 46=N160, 48=R162, 61=N174, 68=W181, 71=E184`). AF3's MSA/Pairformer stack overrides a single query mismatch against a deeply conserved family column, reconstructing the intact β-Gal binding groove (`glyco_ipTM = 0.89`, `35` contacts, `12` H-bonds).
- **Critical Distinction:** `R186S` remains a valid, literature-backed **wet-lab** single-point control (BLI/SPR + 50 mM lactose washout), where it abolishes the key LacNAc H-bond network; it is simply unsuitable as an **AF3-with-MSA** computational negative control.
- **Exact In-Silico Negative-Control Protocol (for all future M1 `--check-round` runs):**
  1. **Folded Pocket-Ablated Lectin Control (`WT_LECTIN-Gal3C-C173S-7A_ctl`, `is_ctl=1`):** Mutate all **7 canonical β-Gal-contacting residues** in `GAL3C_C173S_SEQ` (`0-based` indices **`44, 46, 48, 61, 68, 71, 73`** = `H158A/N160A/R162A/N174A/W181A/E184A/R186A`) to `Ala`, set `templates = []`, **AND mask ALL homolog rows in `unpairedMsa` and `pairedMsa` at those 7 query columns to `'-'` (gap)** (eliminating evolutionary pocket signal while preserving full β-sandwich core MSA so `apo_pLDDT >= 80`). Pre-check in one `~15 s` AF3 smoke fold: must give `apo_pLDDT >= 75` and `glyco_ipTM < 0.35`, `binds_glyco_ok == 0`.
  2. **Folded De Novo Negative Control (`ntf2_04_pocket_ala_ctl`, `is_ctl=1`):** Mutate only the `5 A` free-holo sugar-pocket residues of `ntf2_04_p3` to `Ala`/`Ser` (preserving the NTF2 hydrophobic core so `apo_pLDDT >= 85`, `0/0/0` hygiene — stronger than `ntf2_04_scrambled_ctl`, which unfolded at `apo_pLDDT = 40.1`). Keep `R186S` strictly for wet-lab delivery tables.

---

## 3. Decision Table: Engineering Options for M1

| Option | Strategy & Key Parameters | Scientific Pro / Con | Efficiency / GPU Budget | Verdict |
|---|---|---|---|---|
| **Option M1-C (DEFAULT PICK)** | **Batch-1 Prioritization + Decoupled M1-A R&D Dry Run:** Lock **`WT_LECTIN-Gal3C-C173S`** (`0.85` on `Sushi4+A3G3F`, `0.45` on `full994`, `Δ=+0.73`, `0` Sushi4 contacts, `0` clash) as the validated Batch-1 M1 module for immediate heterobivalent linking once Track A-v2 delivers `>= 2` passing M2 anchors; run **Option M1-A** (`24` BBs) as a decoupled small dry run after Track A-v2. | **Pro:** Unblocks the highest-probability wet-lab proof-of-concept immediately with an orthogonally validated M1 (`0.85`), while cleanly testing whether inert-wall context RFD4 solves de novo M1 backbone geometry without stalling Batch-1 fusions. **Con:** Batch-1 fusions rely on `WT_LECTIN-*` if M1-A also returns `0` de novo hits (already approved in `WAVE10_MULTIVALENT_PLAN.md` §5). | **0 extra GPU min** to unblock Batch-1 M1; **`~18 min`** for decoupled M1-A 24-BB dry run. Highest ROI per GPU-hour. | **DEFAULT PICK** |
| **Option M1-A (Standalone De Novo Pivot)** | **Inert-Wall Context RFD4 (`24` BBs) -> LigandMPNN -> 2-Seed AF3:** `Sushi4 (549..632, 84 aa)` mutated to inert **`SER`** steric wall (`C_CRDGRP=1, C_SEQ=true, C_HOT=false`) + covalent **12-sugar `A3G3F`** (`146` atoms, `C_CRDGRP=1`, `C_HOT=true` on distal LacNAc `K,N` / `I,L`) + `115–135 aa` `cath_3_10_450` (NTF2) binder (`84 + 146 + 135 = 365 <= 384` tokens). | **Pro:** Directly fixes the geometric root cause — pockets are generated natively around intact `Sushi4 + 12-sugar A3G3F` stem sterics, and the poly-`SER` wall removes sticky target sidechains during diffusion. **Con:** Unproven whether RFD4 v0.0.3 produces high-`ipSAE` single-sequence pockets on flexible covalent glycans; requires LigandMPNN (`0/0/0`) + multi-seed AF3 confirmation. | **`~18 min`** on `work` (`24` BBs ~7 min + LigandMPNN ~1 min + `2`-seed AF3 on top `<= 6` seqs + controls ~10 min). | **Run as decoupled R&D dry run inside M1-C** |
| **Option M1-B (Multi-Seed `af3_hall` on Legacy NTF2)** | **2-Seed Min-Pool / Rotating-Seed + Hard Stereo Gate `af3_hall`:** Evaluate `min(s1, s2)` per step, hard-reject `glyco_stereo_ok == 0` (`loss = +1e6`), raise `w_ipsae_glycan = 3.0`, cap `hbonds <= 12`. | **Pro:** Eliminates single-seed + crushed-sugar reward hacking cleanly. **Con:** Still trapped on free-sugar NTF2 backbones whose rigid pocket entrances clash with `A3G3F` stem (`arm2_graft_clash = 9–399`). Should ONLY be applied as a **downstream polisher on M1-A hits** (`2`-seed `glyco_ipTM >= 0.25`, `stereo_ok == 1`). | **`~35–45 min`** (`~32 s/step`, 2× slower per step) with low hit probability on legacy NTF2 seeds. | **Defer (Polisher-only after M1-A)** |

---

## 4. Exact Pass Gates for the Decoupled Option M1-A Dry Run (`~18 min`, After Track A-v2)

1. **Pre-Run Control Smoke Check (`~30 s`):** Verify `WT_LECTIN-Gal3C-C173S-7A_ctl` (columns `44,46,48,61,68,71,73` masked to `'-'` in MSA, `templates=[]`) passes `apo_pLDDT >= 75` and fails binding (`glyco_ipTM < 0.35`, `binds_glyco_ok == 0`).
2. **Inert-Wall Context RFD4 (`24` BBs) + LigandMPNN (`0/0/0`, `ala_frac <= 0.25`):** Pre-filter `full_bare_clash_3A <= 2`, `sushi4_clash_3A == 0`, `rg_norm <= 2.70`, `f_bur_gal >= 0.65`.
3. **2-Seed Orthogonal AF3 on Real `Sushi4(549..632)+N624 A3G3F` (`seeds 1, 2`) + `bare_sushi4` + `apo`:**
   - **Hard Candidate Pass Gates (BOTH seeds must pass — zero single-seed flukes):**
     - `min_seed(glyco_ipTM) >= 0.40`, `min_seed(ipsae_glycan_min) >= 0.20`, `glyco_stereo_ok == 1` on BOTH seeds,
     - `min_seed(m1_n624_gly_c45) >= 15`, `m1_n624_hbonds >= 6`, `m1_sushi4_c45 <= 5`, `protein_ipTM <= 0.20`,
     - `bare_sushi4_ipTM < 0.25` (`Δ >= +0.25`), `full_bare_clash_3A == 0`, `apo_pLDDT >= 75`, `apo_monomer_ok == 1`, `rg_norm <= 2.70`, `0/0/0`.
   - **Audit Gate:** `argon_audit.py --check-round <m1_a_promoted.tsv> --profile whole_enzyme_check --min-pass-count 1` (`WT_Gal3C_C173S` `+ctl` PASS, `7A_ctl` & `ntf2_04_pocket_ala_ctl` `-ctl` REJECT) exiting **`0` (`ACCEPTED`)**.
   - **Circuit Breaker:** If `0/24` M1-A backbones reach `2`-seed `glyco_ipTM >= 0.25` with `glyco_stereo_ok == 1`, **STOP** de novo M1 generation for Batch 1 and advance **`WT_LECTIN-Gal3C-C173S` × Track A-v2 M2** fusions directly to Stage S3 closed-loop linking & attenuation!
