# Wave 15 diagnosis — why `0/45`, and what is actually wrong

Date: 2026-11-30 · Analyst: Claude Code (Opus) takeover session
Data: `glyco_binders/runs/wave15_multivalent_s4lock/wave15_track15d2_full_scored.json` (45 candidates, 9 states each)
Derived table: `glyco_binders/results/wave15_corrected_triage_2026-11-30.tsv`
Literature: `reference/literature/AF3_GLYCAN_ACCURACY_2026-11-30.md`

> **CORRECTION NOTICE.** The first version of this document (commit `2c57bf9`) claimed the Wave 15
> selectivity gate was "mis-constructed and unwinnable" because it compared the target's Gal-arm
> **mean** ipTM against each decoy's **max**-over-all-glycan-chains ipTM. **That claim was wrong and is
> withdrawn.** Re-reading `evaluate_wave15_candidate_gates()` line by line shows `comp_ip` (the ipTM) is
> computed but **never used** in the pass decision: `intra_ok` is decided purely on 3D geometry, and
> `delta_intra` is explicitly diagnostic — the function's own docstring says so
> (`run_wave15_multivalent_s4lock.py:2127-2131`), and its inline comment correctly cites `W11-60`.
> **The gate is well-designed and W11-60-compliant.** I misread it. The corrected diagnosis is below;
> the findings that do not depend on that misreading (§3–§7) are unchanged and were independently verified.

---

## BOTTOM LINE

**Wave 15's `0/45` is a GENUINE scientific verdict, and the verdict is DOA mode #1.** Decoy-state
**core-fucose contact blocks 37/45 candidates (82%)**, and in **26/45 (58%)** that happens on a
**covalently intact** decoy model, so it is real binding behaviour and not a model artifact. The designs
are engaging the invariant core-Fuc/stem — precisely the pre-registered failure mode the counter-screen
exists to catch. **The round worked.**

AF3 covalent bond tears are a large, separate problem (34/45 candidates, 27–56% per state) that wastes
roughly half the compute and corrupts any statistic aggregated without an integrity filter — **but they
are not what gates the outcome**: of the 45 candidates, only **4** are blocked by tears alone, and after
checking every existing diffusion sample, **at most 2** could flip with zero additional GPU
(see §8). Fix tears for data hygiene, not as a path to winners.

Blocker profile of `intra_selectivity_ok` across the 45 candidates:

| blockers | n |
|---|---|
| core-Fuc **+** broken bonds | 24 |
| core-Fuc only | 8 |
| broken bonds only | 4 |
| broken bonds + target `ngal != 3` | 4 |
| core-Fuc + target `ngal != 3` | 3 |
| all three | 2 |
| **none (would pass)** | **0** |

Blocked with **no** broken-bond involvement at all — i.e. unambiguously genuine science: **11/45**.

The two causes in detail:

1. **Core-fucose contact in the decoy states** — the gate requires `core_fuc_c45 == 0` in *every* decoy
   state. Failure rates: **`a3g1f` 22/37 (59%)**, `iso1` 21/45 (47%), `a3g0f` 12/37 (32%), `iso2` 6/37 (16%).
   This is **genuine science**: it is the project's pre-registered **DOA mode #1** (stem/core-Fuc binding,
   88–97% off-target) showing up exactly where it should be caught.
2. **AF3 broken glycan bonds** — the gate also requires `n_broken_glycan_bonds == 0` per state. Failure
   rates: **`iso1` 20/45 (44%)**, `a3g0f` 10/37 (27%), `a3g1f` 6/37 (16%), `iso2` 5/37 (14%); on the
   target state itself **12/45 (27%)** and on `n523_ctld_a3g3f` **25/45 (56%)**. This is **model artifact**
   (`W11-58`), not design quality, and it is destroying roughly half the round.

The valency logic everyone worried about is **fine**: the `ngal_ok` and `empty_ok` sub-conditions
(correct Gal count per glycoform, and phantom-Gal-free empty pockets) fail **0 times across all four
decoy states and all 45 candidates**. Only `pos_ngal_3d != 3` on the target side trips, in 9/45.

**So the single highest-leverage fix is not a design change — it is eliminating the 27–56% AF3 covalent
bond-tear rate.** Until that is fixed, up to half of every glyco round is being thrown away for reasons
unrelated to the molecules.

| sub-condition of `_check_intra_state` | `a3g0f` | `a3g1f` | `iso1` | `iso2` | verdict |
|---|---|---|---|---|---|
| `ngal_ok` (Gal count matches glycoform) | 0 | 0 | 0 | 0 | **never fails** |
| `empty_ok` (no phantom Gal in absent pocket) | 0 | 0 | 0 | 0 | **never fails** |
| `core_fuc_c45 == 0` | 12/37 | **22/37** | 21/45 | 6/37 | real science (DOA #1) |
| `n_broken_glycan_bonds == 0` | 10/37 | 6/37 | **20/45** | 5/37 | model artifact (W11-58) |

(target side: `pos_ngal_3d != 3` in 9/45)

**So the highest-leverage action is a design change after all: drive binder contacts off the invariant
core fucose.** My earlier claim in this document that fixing the bond-tear rate was "the highest-leverage
fix by far" is **withdrawn** — §8 shows it would flip ≤2 candidates.

---

## 8. Can the torn models be rescued for free? Mostly yes — but it barely moves the round

AF3 writes **5 diffusion samples per seed** (`seed-*_sample-0..4/model.cif`), while the scorer reads only
the top-ranked `<state>_model.cif`. Since bond tears are a per-sample diffusion artifact, a lower-ranked
sample of the same state may be intact — recoverable at **zero GPU cost**.

Audited all 188 scored glyco state-directories × 6 models each (940 sibling samples) with the project's
own `check_covalent_glycan_bonds` (`max_bond_A = 2.2`), on `work`:
`glyco_binders/scripts/audit_af3_sample_covalent_rescue.py` →
`wave15_sample_rescue_audit.json`.

| state | dirs | chosen model torn | **rescuable** | unrecoverable | intact samples |
|---|---|---|---|---|---|
| `pos_n624_a3g3f` | 39 | 11 | **7** | 4 | 84/195 |
| `n624_a3g0f` | 26 | 6 | **4** | 2 | 72/130 |
| `n624_a3g1f` | 25 | 3 | **3** | 0 | 87/125 |
| `n624_a4g2f_iso1` | 36 | 18 | **11** | 7 | 61/180 |
| `n624_a4g2f_iso2` | 30 | 5 | **5** | 0 | 98/150 |
| `n523_ctld_a3g3f` | 32 | 19 | **10** | 9 | 46/160 |
| **total** | **188** | **62** | **40 (65%)** | 22 | 448/940 (48%) |

**65% of torn models have an intact sibling already on disk.** `n523_ctld_a3g3f` is the most tear-prone
state by far (only 46/160 samples intact, 29%), `n624_a3g1f` the least (87/125, 70%).

But the round barely moves: only 4 candidates are blocked by tears alone, and of those only **2** have
*every* torn state rescuable — `w15_15b1_099_t2_s4b_r144s_l4_gs` and
`w15_15a_n174a_hub_ins_m_a3d_h9v0`. That is an **upper bound**: a rescued sample must still satisfy
`core_fuc_c45 == 0` and the remaining geometry conditions, which this audit does not re-score.

The real value of sample-rescue is therefore **statistical, not promotional**: it recovers ~half the
discarded models, which is what one needs to stop every aggregate metric being computed over a
tear-biased subset (only 16/45 candidates currently have both key states intact).

---

## 1. What the gate actually does (corrected)

`evaluate_wave15_candidate_gates()` → `_check_intra_state()`
(`glyco_binders/scripts/run_wave15_multivalent_s4lock.py:2173-2210`):

```python
ok = bool((pos_ngal_3d == 3) and ngal_ok and empty_ok and fuc == 0 and broken == 0)
```

`comp_ip` is computed on the line above and **discarded** for gating purposes. `overall_pass`
(`:2238-2250`) combines `cys_ok, cov_ok, fb_pos_ok, holo_clash_ok, n_gals_pass>=2, core_fuc_c45==0,
core_cf_c45<=12, bare_ok, intra_ok, beats_n523` — **`delta_intra` is absent from it.**

The inline comment at `:2205-2206` states the design intent explicitly and correctly:

> `W11-60`: 3x Gal-3 AF3 counter-screen gates strictly on 3D geometry (`pos==3` vs `<=2/0` + empty
> pocket + 0 Fuc + 0 broken); `G3` vs `G2` thermodynamics is adjudicated by explicit MD `f_3Gal` while
> `delta_intra`/ipTM remain diagnostic.

That is exactly what the playbook requires. **No gate change is warranted.**

## 2. The ipTM diagnostics in the output are meaningless and should stop being read

`delta_intra` and `intra_comp_iptms` **are** computed asymmetrically — target `gal_iptm_mean` (mean over
3 Gal arms) vs decoy `binder_glycan_iptm_max` (max over all 12 glycan chains incl. stem and core-Fuc),
giving the target a median **+0.11** handicap in **45/45**. Since they are diagnostic-only this breaks
nothing, **but the numbers are actively misleading** and were being read as evidence — including by me in
the first draft of this document, and implicitly by any reader of a "`0/45`, median `intra_delta` −0.17"
summary.

They are meaningless for a deeper reason than the asymmetry: **AF3 glycan ipTM carries no glycoform
information in this system.** Paired within candidate (same binder, same AF3 pipeline and MSA — only the
glycan differs), target `A3G3F` (three terminal Gal) vs decoy `A3G0F` (**zero** terminal Gal), n=37:

| metric | target | decoy | median diff | pairs favouring target | p (Wilcoxon) |
|---|---|---|---|---|---|
| **AF3 glycan ipTM (max, like-for-like)** | 0.60 | 0.61 | **0.000** | **16/37** | **0.91** |
| `binder_glycan_iptm_mean` | — | — | — | — | 0.76 |
| `stem_glycan_iptm_max` | — | — | — | — | 0.64 |

A coin flip. Corroborating:

- in **~51%** of target models the max glycan ipTM sits on a **stem chain** — the part *identical in
  every state*
- `a4g2f_iso2` (**two** Gal) scores **higher** than the target (**three** Gal), p=4e-4 — ipTM runs
  *backwards* to Gal valency
- the least-circular contrast (`A3G3F` vs `A3G1F`) shows a weak dose-like signal (+0.05, p=2e-4, 29/37),
  real but below ipTM's 2-decimal granularity

**Published literature agrees** (citations in `reference/literature/AF3_GLYCAN_ACCURACY_2026-11-30.md`):
Huang 2025 *Glycobiology* (10.1093/glycob/cwaf048) — ipTM, PAE and ranking score "fail to capture
glycan-specific conformational errors", pLDDT "unreliable for ligands"; Canner 2025 (bioRxiv
10.1101/2025.09.02.673778) — a predicted **non-binder** (SMAD4–GM1) scored **ipTM 0.82**, accuracy
degrades for sugars ≥3 units (ours is 12); AF3 itself (Abramson 2024) — only **42.1%** of multi-residue
glycans reach <2 Å pocket RMSD, glycans **excluded** from the PoseBusters set.

**Recommendation (reporting hygiene, not a gate change): stop emitting `delta_intra` and
`intra_comp_iptms` into summaries, or rename them to carry an explicit `_DIAGNOSTIC_DO_NOT_GATE` suffix.**
`W11-60` already banned ipTM for `G3`-vs-`G2`; the gate honours that, but the output still invites the
banned inference.

## 3. The round carried no controls

- The 45-candidate manifest contains **zero** control entries (no WT Gal-3C positive, no ablated negative).
- `intra_selectivity_ok` is `True` in **0/233** records across **7,463** JSON files in project history.

With a 0/233 lifetime pass rate and no calibrating positive, the round cannot separate "designs are bad"
from "a sub-condition is unsatisfiable". Given §1, we now know it is mostly the former plus model
artifact — **but that was established by this audit, not by the round itself.** The project's Mandatory
Per-Small-Round Biophysical Circuit Breaker already requires a positive and a negative control per round;
Wave 15 did not comply. **This remains a real governance finding.**

## 4. Several metrics in the scored output are circular — do not cite them as selectivity evidence

Verified by label-shuffle (5,000 permutations) and degeneracy controls:

| metric | status | why |
|---|---|---|
| `n_gals_engaged_c45`, `n_gals_chpi_43A`, `n_gals_o34_33A` | **circular** | capped by composition — `A3G0F` has no Gal, so `0` is the only attainable value (37/37) |
| `gal_iptm_mean/max`, `per_gal_iptm` | **circular** | exactly 0.0 for `A3G0F` by construction |
| `stem_all_bsa_pct` | **tautology** | `100.0` in 37/37 for `A3G0F`, unreachable by the target (0/37) |
| `thickness_near_N_A` | **CONFIRMED BUG — fixed** | see §6 |
| `total_glycan_bsa_A2` | **size-confounded** | target has 12 glycan chains vs 9; per-sugar normalised, p weakens from 3e-7 to **0.010** (70.8 vs 47.8 Å²/sugar) |
| `sushi4_*_bsa_A2` | **survives controls** | binder↔protein contact, not composition-capped (290 vs 125 Å² polar, p=3e-4) |

These are legitimate **necessary conditions** (that is how the gate uses them — correctly). They are not
evidence of *selective affinity*. Note also: over the **same 8 shared stem chains** the target buries
*less* stem than the decoy (362 vs 430 Å², p=4e-5), consistent with Gal engagement displacing stem
contact rather than adding to it.

## 5. The designs prefer N523 over N624 — the cleanest selectivity result available

`N624-A3G3F` vs `N523-A3G3F` is the **only composition-matched contrast in the dataset** — verified
**identical 12 glycan chains on both sides**, so none of §4's confounds apply. Only the *site* differs.

Restricted to models covalently intact on **both** states (n=16 of 45):

| metric | N624 (target) | N523 (off-target site) | pairs favouring N624 | p |
|---|---|---|---|---|
| # Gal engaged | 3.0 | 3.0 | 1/16 | 0.14 |
| # Gal with CH-π | 2.0 | **3.0** | 1/16 | **0.038** |
| # Gal axial O3/O4 H-bond | 2.5 | 3.0 | 1/16 | 0.076 |
| glycan BSA | 696 Å² | **918 Å²** | 5/16 | **0.02** |
| complex pLDDT | 75.4 | **80.7** | 1/16 | **0.00053** |

The designs engage the N523 glycan **as well or better** on every measure, and AlphaFold models the N523
complex **more confidently**. Same direction across all 45 pairs (glycan BSA p=0.0054, pLDDT p=1e-8).

Consequences:

- **N624-over-N523 specificity currently rests entirely on steric exclusion by intact 994-aa Factor C**
  (39/45), **not** on the designed Sushi-4 site-lock foot — which contributes nothing at N523 by
  construction (`sushi4_polar_bsa = 0.0` there in 45/45).
- **6/45 candidates have zero N523 steric clash** — open off-target liability:
  `w15_15b1_099_t2_s4a_r144s_l8_gs`, `w15_15a_n174a_hub_bc_cd_a3d_h9v0`,
  `w15_15a_n174a_hub_bc_cd_3hbd3_h7v1`, `w15_15a_k176a_hub_bc_cd_a3d_h11v0`,
  `w15_15d2_099_t2_s4b_r144s_l20_h18_cctri`, `w15_15b1_099_t6_s4a_n174a_l8_gs_cterm`.
- Per the server-only MS standard, N523's `A3G3F` occupancy is substantially **higher** than N624's, so
  this is **DOA mode #4** materialising, not a minor leak.

## 6. `thickness_near_N_A` was a confirmed bug (now fixed, `W11-63`)

`run_wave14b_trivalent_designs.py:1482-1538` anchors this metric to terminal-Gal **arm "N"**
(`gal_arm_chains.get("N")`), *not* to the glycosylation-site Asn as the name implies. Arm labels remap per
glycoform — the project's own tests assert `A4G2F-Iso1 → {"L":"M","M":"N","N":None}`
(`tests/test_wave14b_trivalent_designs.py:265`) — so `A3G0F`, `A3G1F` and `Iso1` have **no anchor** and
fell through to an initialised `0.0`. Observed: `0.0` in **45/45** `iso1` and **37/37** `a3g1f` *even where
Gals were engaged*, but ≈22 Å for `iso2` (which retains an "N" arm).

My own first pass cited this as "thickness over sequon 25.6 Å vs 0.0 Å, p=2.5e-7" — **pure missing-arm
artifact.** Nothing consumed the metric programmatically and it had zero test coverage, so the fix is
low-risk and is applied: emit `None` when no anchor exists (keeping a genuine `0.0` for "anchor exists,
binder absent"), add a companion `thickness_anchor_arm`, and regression-test both branches.

## 7. `natural_glyco_af3_bench.tsv` should not be used as oracle calibration

Listed in HANDOFF under "files an agent should know". Four independent defects:

1. **Single-sequence MSA.** `scripts/server/run_natural_glyco_af3_bench.sh:30-33` never passes
   `--msa-dir`, so every protein got `unpairedMsa = ">id\nseq"`, `pairedMsa=""`, `templates=[]`
   (`run_natural_glyco_af3_bench.py:214-227`); the real-MSA path (`:216-218`) was never taken. Not the
   input the design pipeline uses.
2. **Residue-number CA-matching bug** (`:312-326`): matches CAs by raw residue number when ≥20 numbers
   overlap. X-ray Fabs use Kabat numbering with insertions; AF3 numbers 1..N, so wrong residues are
   paired. The reported `align_ca_rmsd_A` of 16–18 Å for 3U4E/4FQC is largely artifact —
   sequence-matched re-alignment gives **3.5–8.4 Å**. AF3 *did* fold these; the TSV implies otherwise.
3. **No X-ray positive control** scored through the same ipTM/ipSAE/CH-π pipeline, so no reference scale
   exists. `ch_pi_contacts = 0` in 8/8 runs is uninterpretable.
4. **Chemistry mismatched to our target.** The set is HIV-1 bNAb and FcγRIIIa–IgG1-Fc complexes:
   3SGJ/3SGK glycans carry **terminal GlcNAc, no Gal**; 4FQC is a **sialylated biantennary** glycan;
   3U4E is **oligomannose**. None is tri-antennary, none is terminal-Gal, none is a Gal-binding lectin.
   Our target is tri-antennary, terminal-Gal, zero sialic acid.

(My first draft described this set as "natural lectins". It is not; that framing is withdrawn. The set is
a deliberate *natural glycoprotein-binder* reference, which is reasonable in principle — but items 1–3
are still bugs, and item 4 means it cannot calibrate a terminal-Gal reader whatever the MSA.) The genuine
Gal-lectin structures already in the repo (`glyco_binders/references/ca2_motifs/`: 1AFB, 1AFD, 1AFE,
1KZA, 2XR6) are the right basis.

---

## Recommended actions, in priority order

1. **Drive binder contacts off the invariant core fucose — this is the real blocker and a DESIGN fix.**
   Core-Fuc contact in a decoy state blocks **37/45 (82%)**, and **26/45 (58%)** on covalently intact
   models, so it is genuine binding behaviour. Per state: `a3g1f` 59%, `iso1` 47%, `a3g0f` 32%, `iso2` 16%.
   This is DOA mode #1 and it is the honest scientific verdict on Wave 15. Re-aim MPNN/RFD4 pressure off
   the stem (the `core_cf_chains` `C,D,E,F` = GlcNAc1–Fuc–GlcNAc2–BMA).
2. **Fix the AF3 covalent bond-tear rate for DATA HYGIENE, not for winners.** 34/45 candidates are
   affected (27% `pos`, 44% `iso1`, 56% `n523`); only 16/45 have both key states intact, so every
   aggregate is computed over a tear-biased subset. Cheapest fix is already available: **select the
   top-ranked covalently-intact diffusion sample instead of the top-ranked sample outright** — 65% of
   torn models have an intact sibling on disk (§8), at zero GPU cost. Do NOT expect this to produce
   passes: it flips ≤2 candidates.
3. **Add a positive and a negative control to every counter-screen round**, and refuse to interpret a
   round without them. The circuit-breaker rule already requires this; Wave 15 did not comply.
4. **Stop surfacing `delta_intra` / `intra_comp_iptms`** in summaries, or rename them to
   `_DIAGNOSTIC_DO_NOT_GATE`. They are flat (p=0.91), asymmetric by construction (+0.11), and invite an
   inference `W11-60` already bans.
5. **Make the Sushi-4 foot carry the specificity.** §5 shows the current foot does not discriminate — it
   contributes 0 Å² at N523 yet the binders prefer that site. Design pressure belongs on the foot (polar,
   150–350 Å², zero hydrophobic — currently only 6/45 are in that window, all with forbidden hydrophobic
   BSA of 97–237 Å²), not on more Gal valency.
6. **Keep MD (`f_3Gal`) as the selectivity oracle** — Wave 14's 1.000 vs 0.000 is the only clean
   glycoform separation this project has produced. The gate already defers to it correctly.
7. **Quarantine `natural_glyco_af3_bench.tsv`** until re-run with real MSAs and the alignment fix, and
   re-point oracle calibration at the `ca2_motifs` Gal-lectins.

**Queued as a result of this audit** (filling otherwise-idle Colab slots; both passed the `W11-58`
covalent pre-check with 0 broken bonds):

- `md_w14c_n174a_h9_cctri_n523_ctld_a3g3f_50ns` — the decisive composition-matched **site**-selectivity test
- `md_w14c_n174a_h9_cctri_n624_a3g0f_50ns` — 50 ns MD on the most abundant decoy class

With the two already running (`pos_n624_a3g3f`, `n624_a4g2f_iso1`) this completes a 4-state MD
counter-screen of the Wave 14 intact winner on the oracle the gate itself defers to.

---

### Provenance, corrections and limits

- **Corrected in place:** the "mis-constructed / unwinnable gate" headline (withdrawn, see notice above);
  the "natural lectin" description of the benchmark set (withdrawn); and the use of
  `thickness_near_N_A`, `n_gals_*` and `stem_all_bsa_pct` as selectivity evidence (withdrawn as circular).
- Statistics are paired-within-candidate Wilcoxon signed-rank, tie-corrected, cross-checked against a
  100,000-draw sign-flip Monte Carlo; `scipy`/`numpy` are unavailable on this host so the test was
  implemented in pure Python. Effect sizes are rank-biserial.
- Circularity, label-shuffle, size-confound and pLDDT-confound controls were run by an independent agent
  briefed to break these conclusions; it corrected the first draft on several points (ipTM p is **0.91**,
  not 0.96; Gal-count separations are definitional). Those corrections are incorporated.
- The benchmark-harness audit was likewise independent and **refuted** the first version of §7.
- **Not done:** no AF3 re-run with corrected MSAs; no re-computation of 3SGK/3SGJ glycan RMSD; the AF3
  paper's Supplementary Methods 5.9 / Table 10 were not read; several literature sources were read as
  abstracts only and three are preprints; the covalent bond-tear root cause (§ action 1) is identified
  but not diagnosed to a mechanism.
- No mass-spec occupancy numbers are restated in this file, per the server-only MS rule in `CLAUDE.md`.
  Nothing from this analysis was sent to any external service.
