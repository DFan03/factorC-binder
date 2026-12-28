# Scientific Specification: `N624-B02` Empirical 3-Oracle AF3 N-His vs C-His Placement & Stage-2 Rescue

**Decision / Recommendation (1 line):** **Run a 2-design (`BB25-A`, `BB26-A` / `BB23-A`) end-to-end 3-oracle AF3 N-His vs C-His dry run first, then pause at `NEEDS_APPROVAL` before launching the full 17-winner (`34`-arm, `~102` AF3 jobs) + 17-`-ctl` campaign.**

- **Author:** `Pt · Platinum` (`agents/platinum-director/`, `pro` tier; archived verbatim by `H · Hydrogen`)
- **Date (UTC):** `2026-11-24`
- **Target Cohort:** All `17` `N624-B02` winners (`BB01-A, BB02-A` [v1], `BB23-A` [v2], `BB23-B..C, BB24-A..B` [v2_soluble], `BB25-A..E, BB26-A..B, BB27-A, BB28-A` [v4_big], and separately labeled pre-MPNN `RFD4-25A` [v4_rfd4raw]) + `17` matched `-ctl` controls (`0 Cys`, `0 Pro`, `0 new N-X-S/T`).
- **Linked Deliverables & Plans:** [HANDOFF.md](file://<HOME>/Desktop/protein-design/docs/HANDOFF.md), [N624_CONCLUSION_REPORT.md](file://<HOME>/Desktop/protein-design/docs/N624_CONCLUSION_REPORT.md), [n624_v4.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_v4.py)

---

## 0. `phase_0_sota_tools` — Live SOTA Tool Selection
Separates evergreen composable block lineage, fold-back checks, intact-proenzyme steric triage, and `-ctl` pairing from tool selection:

| Pipeline Stage | Selected Tool (`work`) | Role in N-His vs C-His Campaign |
|---|---|---|
| **Oracles 1, 2 & 3 Structure Prediction** | `AlphaFold 3` (`AF3` local `--offline`) | Oracle 1 clean `Sushi4 574–636` complex, Oracle 2 tagged monomer fold-back, Oracle 3 `arm2 436–650` CTLD competition |
| **All-Atom Relax & Site Energetics** | `tmol FastRelax` + `E_n624_10A` | Post-AF3 sidechain/tag relaxation, post-relax `core_n624_buried_frac`, local `10 Å` interface energy |
| **Interface Scoring & Intact Sterics** | `ipSAE` + 4-model whole-proenzyme clash graft | `d_S4_ipSAE` differential + full-chain (`intact_clash_ok`) and tag-specific (`tag_intact_hv25`, `tag_min_dist_intact_A`) steric checks |
| **Stage-2 Tier-2 Terminal Rescue** | `SolubleMPNN` (`--bias_AA "C:-100,P:-100"`) | Fixed-interface `<= 3 aa` terminal-cap + spacer redesign (`0 Cys`, `0 Pro`, `0 new N-X-S/T`) if both bare tagged termini fail |

---

## 1. Hypothesis — Falsifiable Prediction & Unit of Independence
- **Wet-Lab Standard Tag Procedure (2026-11-24):** Standard linker + His6 format is **`GGGSGGGS` + `HHHHHH`** (**N-His:** `MHHHHHHGGGSGGGS-<full_core>`, `core_slice=[15:15+L]`; **C-His:** `<M_if_needed><core>-GGGSGGGSHHHHHH`, `core_slice=[0:L]` if `M1` else `[1:1+L]`), with full freedom to adjust linker length or terminal cap in Stage-2 Rescue whenever needed so long as `HHHHHH` is present and structure/function are preserved.
- **Objective:** Empirical 3-oracle AF3 Stage-1 primary **N-His** (`MHHHHHHGGGSGGGS-<full_core>`, `core_slice=[15:15+L]`) vs **C-His** (`<M_if_needed><core>-GGGSGGGSHHHHHH`, `core_slice=[0:L]` if `M1` else `[1:1+L]`) placement and Stage-2 rescue across all `17` `N624-B02` winners + `17` `-ctl` controls (`0 Cys`, `0 Pro`, `0 new N-X-S/T`).
- **Falsifiable Hypothesis:** Direct 3-oracle AF3 refolding (Oracle 1: clean `Sushi4 574–636` + `tmol FastRelax` + full-chain & tag-specific 4-model intact clash; Oracle 2: tagged monomer `core_mono_pLDDT >= 80, core_mono_RMSD <= 2.0 Å`; Oracle 3: `arm2 436–650` CTLD competition) distinguishes tag-tolerant termini from tag-perturbed conformations (`tag_steals_n624`, core distortion, CTLD decoy shift), while Stage-2 Rescue (triggered only if both standard `GGGSGGGS` arms fail: Tier 1 short minimal `GS` [`MGSHHHHHHGS-` / `-GSHHHHHH`] + extended `(GGGGS)3`; Tier 2 fixed-interface `<= 3 aa` terminal-cap + spacer SolubleMPNN redesign) recovers any tag-sensitive scaffold.
- **Unit of Independence:** `parent_backbone_id` / candidate pair (`N-His` vs `C-His` evaluated head-to-head on each of the `17` `N624-B02` winners across independent scaffolds).

---

## 2. Construct Architecture & Chaperone Dataframe Block Contracts (`block_io_schema`)

### Stage-1 Standard `GGGSGGGS` Tag Construct Definitions (`L = len(core)`)
1. **N-His Construct (`N_his`, Wet-Lab Standard):**
   - Sequence: `MHHHHHHGGGSGGGS-<full_core>`
   - Core slice index (0-based Python slice): `core_slice = [15:15+L]`
   - Composition rule: `0 Cys`, `0 Pro` (pre-MPNN `RFD4-25A` retains its separate `RFD4-*` cohort label; added tag/linker residues add `0 Cys`, `0 Pro`, and `0 new N-X-S/T`).
2. **C-His Construct (`C_his`, Wet-Lab Standard):**
   - Sequence: `<M_if_needed><core>-GGGSGGGSHHHHHH` (prepend initiator `M` only when `<core>` does not already start with `M1`)
   - Core slice index (0-based Python slice): `core_slice = [0:L]` if `<core>` starts with `M1`, else `[1:1+L]`
   - Composition rule: `0 Cys`, `0 Pro` (same `RFD4-*` core exemption for `RFD4-25A`), `0 new N-X-S/T`.

### Resumable Stage Blocks
| Block | Stage | Input | Operations & Key Outputs | Checkpoint |
|---|---|---|---|---|
| **B1** | **Construct Builder & Sequence Gate** | `17` `N624-B02` cores (`L`) | Emit `34` standard `GGGSGGGS` tagged arms (`17 N-His`, `17 C-His`) with exact `core_slice`, verifying `0 Cys`, `0 Pro` (outside `RFD4-*` native core), and `0 new N-X-S/T` | `.done_b1_constructs` |
| **B2** | **Oracle 1 (`Sushi4` Refold + Relax + Intact Clash)** | `34` tagged arms + `Sushi4 574–636` | AF3 refold + `tmol FastRelax` + 4-model whole-proenzyme clash graft -> `core_CA_RMSD_to_untagged`, `core_n624_buried_frac`, `core_n_c45`, `E_n624_10A`, `tagged_ipTM`, `delta_ipTM`, `d_S4_ipSAE`, `tag_steals_n624`, `intact_clash_ok`, `tag_intact_hv25`, `tag_min_dist_intact_A` | `.done_b2_oracle1_s4` |
| **B3** | **Oracle 2 (Tagged Monomer Self-Fold)** | `34` tagged arms (monomer) | AF3 monomer refold -> `core_mono_pLDDT`, `core_mono_RMSD` (sliced on `core_slice` against untagged core) | `.done_b3_oracle2_mono` |
| **B4** | **Oracle 3 (`arm2` CTLD Competition)** | `34` tagged arms + `arm2 436–650` | AF3 multi-domain competition -> `arm2_stays_on_n624`, `d_arm2_bur` | `.done_b4_oracle3_arm2` |
| **B5** | **Stage-2 Rescue (Only if Both `GGGSGGGS` Arms Fail)** | Designs with `0` passing arms in `B2–B4` | **Tier 1:** short minimal `GS` (`MGSHHHHHHGS-<core>` / `<M_if_needed><core>-GSHHHHHH`) + extended `(GGGGS)3` (`MHHHHHHGGGGSGGGGSGGGGS-<core>` / `<M_if_needed><core>-GGGGSGGGGSGGGGSHHHHHH`); **Tier 2:** fixed-interface `<= 3 aa` terminal-cap + spacer SolubleMPNN redesign (`HHHHHH` retained, `0 Cys, 0 Pro, 0 new N-X-S/T`), re-scored across Oracles 1–3 | `.done_b5_rescue` |
| **B6** | **Winner Selection & `-ctl` Oracle 2 Pairing** | Winning tag/rescue spec per design + `17` `-ctl` cores | Apply winning tag/rescue architecture to each matched `-ctl`; verify Oracle 2 (`-ctl2` fallback if needed) | `.done_b6_controls` |

---

## 3. Hard Gates & Composite Winner Selection
Every nominated tagged design arm must pass **all** quantitative hard gates across Oracles 1–3:

- [ ] **Composition & Sequon Gate:** `0 Cys`, `0 Pro` on all MPNN constructs and all tag/linker/cap additions (`RFD4-25A` separately labeled under `RFD4-*`), and `0 new N-X-S/T` sequons.
- [ ] **Core Structural Preservation Gate (Oracle 1):** `core_CA_RMSD_to_untagged <= 2.0 Å` (computed strictly over `core_slice` Cα atoms after target superposition).
- [ ] **Post-Relax Target Burial & Contact Gate (Oracle 1):** `core_n624_buried_frac >= 0.75` AND `core_n_c45 >= 2` AND `E_n624_10A < 0`.
- [ ] **Tag Non-Interference Gate (Oracle 1):** `tag_steals_n624 == 0` (the His-tag/spacer tail itself must not supply the N624 contact or burial).
- [ ] **Confidence Retention Gate (Oracle 1):** `(delta_ipTM >= -0.08 or tagged_ipTM >= 0.65)`.
- [ ] **Whole-Proenzyme & Tag-Specific Steric Gate (Oracle 1):** `intact_clash_ok == 1` AND `tag_intact_hv25 == 0` across all 4 intact proenzyme reference models.
- [ ] **Tagged Monomer Foldability Gate (Oracle 2):** `core_mono_pLDDT >= 80` AND `core_mono_RMSD <= 2.0 Å`.
- [ ] **Multi-Domain CTLD Competition Gate (Oracle 3):** `arm2_stays_on_n624 == 1` (using paired `>= 0.35` burial baseline on legacy `BB01-A`).

### Composite Winner Score (N-His vs C-His Tie-Breaker Among All-Gate Passers)
When both `N-His` and `C-His` pass every hard gate on a given design, select the winning terminus maximizing:

```text
composite_score = 2.0 * d_arm2_bur
                + 2.0 * d_S4_ipSAE
                - 0.5 * core_CA_RMSD
                + 0.05 * min(tag_min_dist_intact_A, 20)
```

If **neither** standard `GGGSGGGS` arm (`N-His` or `C-His`) clears all hard gates, route that design to **Stage-2 Rescue**:
1. **Tier 1 (Linker Sweep, Preserving `HHHHHH`):** Test short minimal `GS` (`MGSHHHHHHGS-<full_core>`, `core_slice=[11:11+L]`; `<M_if_needed><core>-GSHHHHHH`, `core_slice=[0:L]` if `M1` else `[1:1+L]`) and extended `(GGGGS)3` (`MHHHHHHGGGGSGGGGSGGGGS-<full_core>`, `core_slice=[22:22+L]`; `<M_if_needed><core>-GGGGSGGGGSGGGGSHHHHHH`, `core_slice=[0:L]` if `M1` else `[1:1+L]`) across Oracles 1–3.
2. **Tier 2 (Terminal-Cap + Spacer SolubleMPNN Redesign):** If Tier 1 remains blocked, run fixed-interface (`<= 3 aa` terminal-cap + spacer) SolubleMPNN redesign (`HHHHHH` retained, `0 Cys`, `0 Pro`, `0 new N-X-S/T`) and re-evaluate across Oracles 1–3.

---

## 4. Negative Controls (`-ctl` Inheritance & Oracle 2 Verification)
- **Inheritance Rule:** Every `-ctl` (`17` interface-scrambled negative controls in `N624-B02`) inherits its parent binder's exact winning tag/rescue construct architecture (same standard `GGGSGGGS` N-His/C-His, Tier-1 `GS` / `(GGGGS)3`, or Tier-2 cap/spacer format and initiator `M` convention).
- **Mandatory Verification (Oracle 2):** Every tagged `-ctl` must pass Oracle 2 monomer folding:
  - `core_mono_pLDDT >= 80`
  - `core_mono_RMSD_to_untagged_ctl <= 2.0 Å`
  - Plus `0 Cys`, `0 Pro`, and `0 new N-X-S/T`.
- **Fallback Rule:** If a tagged `-ctl` fails Oracle 2 (`core_mono_pLDDT < 80` or `core_mono_RMSD_to_untagged_ctl > 2.0 Å`), generate and verify a replacement interface-scrambled control (`-ctl2`) on the same parent scaffold under the identical winning tag architecture.

---

## 5. Dry Run Plan & Human Approval Gate
- **Dry-Run Scope:** Run **`2` representative designs** (`BB25-A` and `BB26-A` / `BB23-A`, i.e., `4` standard `GGGSGGGS` tagged arms = `12` AF3 jobs across Oracles 1–3) end-to-end on `work` under `<DATA_ROOT>/pd/runs/<date>_N624_histag_dryrun/` (`MODE=dryrun`), verifying `nvidia-smi` idle first.
- **Dry-Run Acceptance Criteria:**
  1. Exact `core_slice` indexing verified (`[15:15+L]` for standard `MHHHHHHGGGSGGGS-<full_core>` `N-His`; `[0:L]` if `M1` else `[1:1+L]` for `<M_if_needed><core>-GGGSGGGSHHHHHH` `C-His`) with zero sequence/residue-offset drift.
  2. All Oracle 1 (`Sushi4` + `tmol FastRelax` + 4-model `tag_intact_hv25`), Oracle 2 (tagged monomer), and Oracle 3 (`arm2` competition) columns, hard gates, and `composite_score` values populate cleanly with `0` NaN/schema errors.
  3. Matched `-ctl` inheritance and Oracle 2 verification succeed end-to-end.
- **Mandatory Approval Gate (`CLAUDE.md`):** Stop immediately at **`NEEDS_APPROVAL`** once the 2-design dry run passes, report dry-run metrics and projected wall-clock time to the User, and launch the full **`17`-design (`34`-arm, `~102` AF3 jobs + `17` `-ctl` Oracle 2 jobs)** production batch **ONLY after explicit User sign-off**.
