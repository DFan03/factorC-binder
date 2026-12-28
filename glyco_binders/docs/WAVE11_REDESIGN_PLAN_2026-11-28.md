# Wave 11 Redesign Plan (`2026-11-28`, `N624-G01`)

**Date:** `2026-11-28` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`, glycosylated-`N624`-specific heterobivalent AND-gate)
**Status:** User-approved (`2026-11-28`) — Phase 0 Batch-1 Freeze in progress; Phase 1 skipped; `N624-B02` untouched.

---

## 1. User-Approved Choices & Standing Guardrails (`2026-11-28`)

1. **Compute Topology (`<WORKSTATION>` Hub + `work` A100-80GB -> Parallel Colab):** Configure `colab` CLI (`google-colab-cli 0.8.0`, `904.94 CU`) on `<WORKSTATION>` (central orchestrator hub), using `work` A100-80GB for the quick Phase 2 (`1 × 120`-step) dry-run pilot and local intact `full994` validation, then switching to parallel `google-colab-cli` runs (`904.94 CU`) for Phase 3 trajectories once Drive `af3.bin` staging is confirmed and the Phase 2 GO Gate passes.
2. **CTLD Ground Truth & Skip Phase 1:** Retire the `411..726` cut-crop (where `LCCL<->Sushi4` hinged `15.30 A` and `CTLD` swung `13–18 A` unanchored) and retire `REQUIRE_ALL_BETA=1`. Restore α-helical and α+β folds; validate in the inner loop on `Sushi4 + N624 A3G3F` guarded by a CPU `full_bare` clash shell, and in the outer gate directly on intact `994-aa` Factor C (`full994`).
3. **Option 3A (Batch-1 Freeze + Pure *De Novo* Constrained `AF3H`):** Freeze the `7` Argon-`ACCEPTED` Wave 10 intact `full994_pass=1` leads (`Gal3C`/`g08_c03`/`g08_c08` × `099`/`052`) as Phase 0 Batch-1, and execute **Pure *De Novo* Constrained `Alphafold3-Hallucination` (`AF3H`)** (`4` context-born seeds + `2` blank negative controls; strictly `0 Cys / 0 Pro / 0 sequon`) in Phases 2–3. Retain evolved `g08_c03`/`g08_c08` only as the Phase-3 NO-GO fallback.
4. **Standing Guardrails:**
   - **Tagless Delivery:** Ignore `His6` completely in Wave 11 (user adds cleavable SUMO-His downstream).
   - **Sequence Hygiene:** Strictly `0 Cys / 0 Pro / 0 N-X-S/T sequon` on every *de novo* sequence.
   - **Orthogonal Validation Stack:** `tmol 0.2.0` + `ReGlyco` + `100 ns gmx MD` (never Boltz-2 / BoltzGen).
   - **Stage-1 Protection:** `ready_to_test/N624-B02_2026-11-24/` remains completely frozen and untouched.

---

## 2. Wave 11 Execution Roadmap (Phases 0–5)

| Phase | Scope & Deliverable | Compute / Target | Exit / Stop Gate |
| --- | --- | --- | --- |
| **Phase 0** | **Wave 10 Batch-1 Freeze** (`7` tagless intact `full994_pass=1` leads into [wave10_g01_batch1_2026-11-28](file://<HOME>/protein-design/glyco_binders/results/ready_to_test/wave10_g01_batch1_2026-11-28/manifest.tsv)) | CPU verification + Argon audit | `7/7` sequences verified tagless, checksummed, `N624-B02` untouched |
| **Phase 1** | *SKIPPED per user decision* (`411..726` cut-crop & `REQUIRE_ALL_BETA=1` retired) | — | — |
| **Phase 2** | **`af3_hall` Hardening & Quick Pilot** (implement 6 fixes below; run `1 × 120`-step pilot + verify `4` context-born seeds + `2` blank controls on `Sushi4+N624 A3G3F` + `full_bare` shell) | `work` A100-80GB | Pilot GO Gate + Argon `ACCEPTED`: context seeds beat blank controls, `0 Cys/0 Pro/0 sequon`, `full_bare_clash=0` |
| **Phase 3** | **Pure *De Novo* Constrained `AF3H` Production (`M1 -> M2`)** (`4` context-born seeds + `2` blank controls; glycan-first *de novo* α/α+β M1 + loop-break/detuned M2; fallback to `g08_c03`/`g08_c08` if NO-GO) | Parallel `colab` (`904.94 CU`, post-`af3.bin` Drive staging) | **Phase-3 Stop Gate:** `>= 2` *de novo* `0/0/0` M1 leads pass `Sushi4+N624` 3-seed + intact `full994_n624` |
| **Phase 4** | **Fusion Assembly (Linear vs Domain-Insertion / CP) & 5 AF3 Gates** (`M1->M2` `Kd_2` `0.5–5 uM`, `4–6 A` cushion, intact `full994_n624`, `full994_bare`, `full994_dual`, `apo 2x homodimer`) | `work` A100-80GB | Pass all 5 mandatory AF3 gates (`Argon` `--check-round` `ACCEPTED`, `N624 > N523` `sel_ok=1`) |
| **Phase 5** | **Orthogonal Physics Stack & Batch-2 Freeze** (`tmol 0.2.0` + `ReGlyco` + `100 ns gmx MD` -> `ready_to_test/`) | CPU / `work` | MD persistence (`RMSD`/`SASA`/glycan H-bonds) + Argon final Gate B freeze |

---

## 3. Required `af3_hall` Engineering Fixes (6 Mandatory Items Before Phase 2/3)

1. **Pure *De Novo* Alphabet & Sequon Lock:** Enforce `0 Cys / 0 Pro / 0 N-X-S/T` directly in hallucination logits/loss and post-relax sequence validation.
2. **Exact Pairwise `chain_pair_iptm` Objective:** Replace diluted `chain_iptm[1]` (`1/13` glycan scaling bug) with exact `chain_pair_iptm[binder][glycan]` + `N624` glycan interface contact/H-bond loss (glycan-first anchoring).
3. **CPU `full_bare` Intact-Enzyme Steric Clash Shell:** Penalize heavy-atom clashes against intact `994-aa` `full_bare` (excluding flexible loop `630..669`) inside the `Sushi4+N624` inner loop so candidates cannot occupy the `CTLD` or `LCCL` space.
4. **Loop-Break / Surface-Exposure Guard & α/α+β Fold Restoration:** Remove `REQUIRE_ALL_BETA=1` so compact α-helical and α+β globular folds (`rg_norm <= 2.70`, `apo_pLDDT >= 85`, `solubility` loss) are sampled cleanly with `0` unliganded rod collapse.
5. **Zero-Leakage MSA Policy (`pairedMsa=""`):** Never attach cross-species `pairedMsa` to *de novo* or chimeric templates to prevent artificial Factor C receptor pull.
6. **Mature-Chain `-25 aa` Coordinate Mapping & Glycan Stereo Check:** Enforce explicit `P28175 N624 = resi 599` (`994-aa`) / `resi 51` (`549..632`) mapping and `glyco_stereo_ok` (`NAG C1–ND2 <= 2.80 A`, `0` `2.2 A` clashes).

---

## 4. Fusion Architecture, Affinity Tuning & Mandatory Gates

### `M1 -> M2` Coupling & Attenuation Rules
- **Glycan-First `M1` Priority:** Establish stereospecific `N624 A3G3F` engagement on `M1` first (`Glyco >> Bare`), preventing glycan-blind `M2` driving bare-enzyme binding (`full994_bare`).
- **`M2` Affinity Detuning (`Kd_2` `0.5–5 uM`) & `4–6 A` Cushion:** Tune `M2` Pocket #4 affinity into the `0.5–5 uM` weak-anchor regime (verified by `StaB-ddG`/`ThermoMPNN-D`/`tmol 0.2.0` concordance, never ranked by standalone `AF3 ipTM`) with a `4–6 A` steric cushion from `CTLD` (`m2_ctld_c45 = 0`).

### Topology Selection Rules (Linear vs Domain Insertion / CP)
- **Linear (`M2–L–M1` or `M1–L–M2`):** Permitted when C/N termini align within `<= 6 aa` (`DSASSS`/`GSASNG`, `0 Cys / 0 Pro / 0 sequon`) without spanning `15+ aa` or hinging `CTLD`.
- **Tier-1 Domain Insertion (`M1_1–L1–M2–L2–M1_2`):** Preferred when inserting `M2` into a surface-exposed `M1` loop reduces inter-domain hinge entropy, aligns `Pocket #4` (`Sushi4/5c`) with `N624 A3G3F` geometry, and eliminates `N523` swing.
- **Tier-2 Circular Permutation (CP):** Allowed on `M1`/`M2` only if native termini geometry forces `> 6 aa` linkers or induces apo `M1–M2` collapse, gated by `apo_pLDDT >= 85` and `apo_noncollapse_ok = 1`.

### 5 Mandatory AF3 Validation Gates
1. **Gate 1 — Apo Monomer Non-Collapse:** `apo_pLDDT >= 85`, `apo_intra_domain_contacts <= 10`, `apo_noncollapse_ok = 1`.
2. **Gate 2 — Apo `2x` Homodimer Domain-Swap Gate:** `homodimer_ipTM < 0.25` (no intermolecular domain swapping / dimerization).
3. **Gate 3 — Intact `994-aa` `full994_n624` vs `full994_bare` AND-Gate (`>= 2/3` seeds):** `s4 >= 10`, `s5c >= 6` (or verified Pocket #4 engagement), `m2_ctld = 0`, `m1_n624 >= 20`, `clash_22A = 0`, positive `Δ = full994_n624 - full994_bare >= +0.10`.
4. **Gate 4 — Intact `full994_dual` (`N523+N624`) & `full994_n523_only` Specificity:** `sel_ok = 1` (`m1_n624 >= 20, m1_n523 = 0, clash_22A = 0`) and positive `N624 - N523_only` `Δ > 0`.
5. **Gate 5 — Calibrated Ablation Controls:** Matched `M1-dead`, `M2-dead`, and `double-null` controls must fail (`full994_pass = 0`), passing `argon_audit.py --check-round` with `exit 0` (`ACCEPTED`).

### Hard GO / NO-GO Stop Gates
- **Phase-2 Dry-Run Stop Gate:** Abort/fix `af3_hall` if blank negative controls match context-born seeds or if any `Cys`/`Pro`/sequon or `full_bare` clash leaks.
- **Phase-3 M1 Stop Gate:** If pure *de novo* `AF3H` fails to produce `>= 2` passing `0/0/0` M1 leads after dry-run tuning, execute **Option 3A Fallback**: advance evolved `g08_c03`/`g08_c08` + Tier-1 domain insertion (`M1_1–L1–M2–L2–M1_2`) to solve `full994_dual` `N523` competition.
- **Phase-5 Orthogonal Stop Gate:** Reject any fusion whose `N624` glycan contacts or `Pocket #4` occupancy collapse during `100 ns gmx MD` or fail `ReGlyco` stereochemistry.
