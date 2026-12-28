# Wave 15 `15c1` Stage-0 gate audit — the 112 candidates do not fold as designed

Date: 2026-11-30 · Author: Claude Code (Opus) takeover session
Companions: `docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md`, `docs/WAVE16_PRELAUNCH_REVIEW_2026-11-30.md`

> **BOTTOM LINE: `15c1` reports 109/112 Stage-0 apo passes, but the gate is pTM-only. The de novo
> designed foot — the 27–37 residues that are the entire point of the track — sits 13–32 Å from the
> RFD4 backbone it was designed on, in 0/56 unique designs. AF3's own pLDDT and PAE agree. Do NOT
> spend the 1341 staged AF3 jobs on these candidates until the Stage-0 gate measures the foot.**

## 1. What happened

`15c1` finished at `2026-11-30T12:00:28Z` (`status: WAVE15_RFD4_END_TO_END_DONE`,
`<DATA_ROOT>/logs/wave15_rfd4_b2_c1_n48.log`) and emitted a 3-shard AF3 plan: **1341 JSONs**
(`shard_colab1` 505, `shard_colab2` 505, `shard_work` 331).

Reported RFD4 summary:

| Track | Stage-0 apo pass | `stage0_apo_ptm_min` | assembled candidates |
|---|---|---|---|
| `15b2_s4_miniprotein` | 0/56 | 0.85 | 0 |
| `15c1_loop54_57` | 54/56 | 0.80 | 28 |
| `15c1_cterm_foot` | 55/56 | 0.80 | 28 |

Read against Track `15-b2`'s `0/56`, that looks like the fold problem was solved. It was not.

## 2. The gate measures only pTM

Every `15c1` candidate in `wave15_multivalent_manifest.json` carries exactly two structural fields
from Stage 0: `stage0_apo_ptm` and `stage0_apo_gate_min`. There is **no `scrmsd`, no `plddt`** — grep
the candidate keys and confirm. Compare `evaluate_stage0_apo_candidate` in
`run_wave15_multivalent_s4lock.py`, whose `STAGE0_APO_GATES` do carry `scrmsd_max` and `plddt_min`:
the `15c1` path recorded neither.

This is the `W11-65` family of defect — a confidence number standing in for a geometry number — and it
is the same blind spot that let Track `15-b2` look survivable while its backbones were 17 Å off spec
(`glyco_binders/results/wave15_mb22_15b2_apo_scored.tsv`).

**Why pTM cannot see the failure here.** Each Stage-0 apo prediction covers the
`rep1_asym_foot` domain only (164 or 169 aa), of which the de novo designed foot is just **27–37
residues**; the remainder is a frozen, real MSA domain. Segment arithmetic from the manifest closes
exactly — `frozen_n_prefix + foot_len_aa + frozen_c_suffix == domain length`
(`53+30+81 = 164`, `138+31+0 = 169`) — so roughly 80% of every scored domain is a structure AF3 already
knows. A global pTM of 0.82–0.90 is carried by that frozen majority.

## 3. The number the gate never computed

Both CIFs were already on disk for all 112 candidates, so this cost **zero GPU**:
`glyco_binders/scripts/score_wave15_15c1_foot_scrmsd.py` superposes the apo prediction (chain `A`)
on the RFD4 backbone (chain `B`, equal length — verified, no truncation) and reports three RMSDs.

Results on **unique apo designs** (see §5 on n):

| | `15c1_loop54_57` (n=28) | `15c1_cterm_foot` (n=28) |
|---|---|---|
| `rmsd_frozen_A` (scaffold) | 0.23 / **0.26** / 0.30 Å | 0.24 / **0.27** / 0.30 Å |
| `rmsd_global_A` (conventional scRMSD) | 4.09 / **6.31** / 8.88 Å | 5.24 / **7.23** / 12.14 Å |
| `rmsd_designed_on_frozen_A` | 12.95 / **18.58** / 24.36 Å | 14.95 / **21.61** / 31.98 Å |
| pass designed ≤ 2.0 Å | **0/28** | **0/28** |
| pass global ≤ 2.0 Å | **0/28** | **0/28** |
| `stage0_apo_ptm` range | 0.82–0.88 | 0.86–0.90 |

`rmsd_designed_on_frozen_A` is the decisive column: superpose on the **frozen** residues, then measure
the **designed** residues in that frame, so the designed region is never allowed to drive its own
alignment.

**The frozen column is a built-in positive control.** The frozen scaffold reproducing to 0.26 Å means
the CIF parsing, the chain mapping (`A` ↔ `B`) and the Kabsch fit are all correct — a bug in any of
them could not yield 0.26 Å on 56/56 designs. Do not accept the designed-foot numbers without this
control, and do not dismiss them while it holds.

## 4. AF3's own confidence agrees, with no superposition involved

`glyco_binders/scripts/audit_wave15_15c1_stage0_confidence.py` reads CA pLDDT from the CIF B-factor
column and the `pae` matrix from `*_confidences.json`. No coordinate fit anywhere, so this is an
independent line of evidence from §3 (n = 56 per recipe, i.e. all rows):

| | `15c1_loop54_57` | `15c1_cterm_foot` |
|---|---|---|
| CA pLDDT, frozen scaffold (med) | 97.7 | 97.5 |
| CA pLDDT, designed foot (med) | **57.1** | **71.4** |
| designed lower than frozen | **56/56** | **56/56** |
| PAE frozen↔frozen (med) | 1.90 Å | 1.91 Å |
| PAE designed↔designed (med) | 12.33 Å | 9.14 Å |
| PAE **designed↔frozen** (med) | **21.19 Å** | **12.62 Å** |
| ratio designed-frozen / frozen-frozen > 2× | **56/56** | **56/56** |

A designed↔frozen PAE of 21 Å means AF3 cannot place the foot on the scaffold it is covalently
attached to, while placing the scaffold against itself to 1.9 Å. pLDDT ~57 over the designed residues
is below the usual "disordered" threshold.

**The `loop54_57` geometry forecloses the easy objection.** Its foot is flanked by frozen residues on
*both* sides (`frozen_n_prefix = 53`, `frozen_c_suffix = 81`), so it is a constrained internal
insertion that cannot dangle — and it is still 12.95–24.36 Å off. Only `cterm_foot`
(`frozen_c_suffix = 0`) is a free terminus, where a large RMSD would be less surprising on its own.

## 5. Honest n — read this before quoting the numbers

The manifest lists **112 candidates**, but these are **56 unique apo predictions × 2 trimerization
topologies** (`hub_cd_db`, `cc_tri_abc`), drawn from only **16 unique RFD4 backbones**. The two
topology rows of a design share one Stage-0 prediction and therefore carry **identical** structural
metrics. So:

- the independent n is **56 designs** (28 per recipe), not 112;
- `glyco_binders/results/wave15_15c1_foot_scrmsd_2026-11-30.tsv` has 112 rows, each unique
  measurement appearing twice — **deduplicate before computing any statistic**;
- the verdict is unchanged either way: **0 pass**, on every n you choose.

An earlier verbal report in this session said "0/112". The correct statement is **0/56 unique designs
(0/112 candidate rows)**.

## 6. What this does and does not establish

**Established.** The `15c1` Stage-0 apo gate does not test whether the designed foot folds as
designed, and when that test is applied, every design fails it by a wide margin, on two independent
measurements.

**Not established.** That the candidates are worthless *as binders*. These are apo monomer
predictions of an isolated domain; the designs are assembled onto `hub_cd_db` / `cc_tri_abc` hubs and
scored in complex, where context could in principle order the foot. That is a hypothesis, and it is
exactly what the 1341 AF3 jobs would test. The argument for not spending them yet is prior
probability plus cost, not proof: a foot with pLDDT 57 and 21 Å PAE against its own scaffold is not a
designed pocket, and Wave 15 has already spent 233 lifetime candidate-states for 0 passes.

**Also not established.** Whether this is RFD4 producing undesignable foot geometry, MPNN failing to
encode it, or AF3 failing to predict it. The frozen scaffold at 0.26 Å shows AF3 is not the problem
for the templated part, but it does not adjudicate the designed part.

## 7. How to verify this in ~5 minutes

Run on `work` (Kabsch over 224 CIFs is compute; never on `<WORKSTATION>`/Mac):

```bash
R=<DATA_ROOT>/pd/runs/wave15_multivalent_s4lock
python glyco_binders/scripts/score_wave15_15c1_foot_scrmsd.py \
  --manifest-json $R/wave15_multivalent_manifest.json \
  --out-json $R/wave15_15c1_foot_scrmsd.json \
  --out-tsv  $R/wave15_15c1_foot_scrmsd.tsv
python glyco_binders/scripts/audit_wave15_15c1_stage0_confidence.py \
  $R/wave15_multivalent_manifest.json
```

Checks that falsify the finding if they fail:

1. `rmsd_frozen_A` must be ≈0.25 Å for essentially every design. If it is large, the alignment is
   wrong and **nothing else in this document can be trusted**.
2. `n_apo_ca == n_bb_ca` for every row (the script errors out rather than truncating; `W11-65`).
3. `frozen_n_prefix + foot_len_aa + frozen_c_suffix == n_apo_ca` (the script asserts this).
4. The two independent measurements must agree in sign: high `rmsd_designed_on_frozen_A` should
   coincide with low designed-region pLDDT and high designed↔frozen PAE.
5. Spot-check one design in PyMOL (`scripts/pymol/cycle_renders.py`) — load the apo CIF and the
   backbone CIF, align on the frozen residues, and look at the foot. The claim is visible by eye.

## 8. Recommended action

1. **Hold the 1341-job AF3 launch.** `shard_work` (331 jobs) is staged and ready in
   `$R/run_shard_work.sh`; the work A100 is idle, so holding costs nothing, while the spend is
   unrecoverable and Colab capacity is currently rationed (account cap 2–3, `A100`/`G4` in
   `observed_shortage_tiers`).
2. **Add scRMSD + designed-region pLDDT to the Stage-0 apo gate** before any further `15c*`
   generation, and record them in the manifest. A pTM-only Stage-0 gate has now produced a false
   positive at scale once (`15c1`, 109/112) and hidden a true negative once (`15-b2`, `W11-65`).
   Suggested thresholds, consistent with the rest of the project: designed-region RMSD ≤ 2.0 Å vs the
   RFD4 backbone, designed-region mean pLDDT ≥ 70, designed↔frozen PAE ≤ 2× the frozen↔frozen value.
3. **If a diagnostic run is wanted anyway**, launch `shard_work` on the idle A100 only — it is the
   free resource — and hold both Colab shards. Treat the result as a test of §6's hypothesis, not as
   a promotion round, and gate promotion on the foot geometry in complex.
4. **Carry the §2 lesson into Wave 16.** Track 16-A's apo pre-organization gate is the same style of
   check (`docs/WAVE16_PRELAUNCH_REVIEW_2026-11-30.md`, Issue 3); it pins `1KJL` coordinates, so the
   equivalent test is RMSD of the pinned pocket against `1KJL` plus pLDDT over the de novo scaffold,
   not a global pTM.

---

### Limits of this audit

Measured CA-only RMSD and AF3-reported pLDDT/PAE on Stage-0 **apo monomer** predictions of the
isolated foot domain. I did not run anything in complex, did not run MD, did not inspect side chains
or the Gal-3 pocket geometry residue-by-residue, and did not look at the 16 RFD4 backbones to ask
whether the designed foot conformations were physically reasonable to begin with — that last question
is the obvious follow-up and would distinguish the three causes left open in §6.
