# Wave 16 pre-launch review — read before launching

Date: 2026-11-30 · Reviewer: Claude Code (Opus) takeover session
Target: `glyco_binders/scripts/run_wave16_denovo_gal3_mini_and_dual.py` (staged on `work`, waiting behind `15c1` `PID 2927396`)
Companion: `docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md`

> **VERDICT: launch Tracks 16-A and 16-B. Do NOT pass `--rescued-15b2-cif` (Recipe 16-C4 is
> latently broken AND rests on designs that do not fold). Add a core-fucose gate before or
> immediately after generation — Wave 16 currently has none, and core-Fuc contact is what killed
> 82% of Wave 15.**

## What is good about Wave 16

Wave 16 is **not** a repeat of the failing de novo approach, and that matters given the Wave 15
results. It is chemistry-seeded: it pins the real `1KJL` Gal-3 carbohydrate-binding motif
(`S3–S6`, residues 145–187, 43 aa, `C173S`) in **both sequence and exact 3D coordinates**
(`C_CRD CoordinateGroup=0`, `C_SEQ`, `C_IDX`) and grows a compact de novo scaffold around it.

That directly sidesteps the failure mode just measured in Track 15-b2, where blank-start de novo
miniprotein backbones did not fold to spec (0/64, median scRMSD **17.03 Å** against a ≤2.0 Å gate —
see `W11-65`). Pinning crystallographic coordinates removes the need for the scaffold to rediscover
the pocket.

Track 16-A also enforces a Stage-0 apo pre-organization gate (`apo pTM >= 0.70, pLDDT >= 84`, pocket
heavy-atom RMSD vs `1KJL` `<= 1.0 Å`, plus a `2x` homodimer check) **before** trimerizing onto
`CC-Tri-ABC`. That is the right discipline and is exactly what Track 15-b2 lacked.

## Issue 1 — Recipe 16-C4 (`16c_bridge_15b2_iface`) must not be used

Two independent reasons:

**(a) It loads the wrong chain, and the CLI cannot fix it.**
`build_track16c_recipes(..., rescued_15b2_chain: str = "B")` (`:1040`) is used at `:1231` and `:1233`
as the binder chain. But Track 15-b2 places its designed miniprotein on chain **`Q`** — the RFD4
assembly is `A=317, B=138, C=138, D=133, Q=67`, confirmed in the spec CIF, every generated CIF, and
the LigandMPNN input PDB (`.fa` header: `num_res=67`, chains `317:138:138:133:67`). There is
**no `--rescued-15b2-chain` CLI flag** — only `--rescued-15b2-cif` (`:2299`) — so passing the CIF
pins 138 residues of the wrong chain as the "Sushi 4 interface lock", with no way to override from
the command line. This is `W11-65` propagating into Wave 16's motif pinning.

**(b) Even with chain `Q`, those coordinates are not real.**
The rescued 15b2 sequences do not adopt the backbone they would be pinned to: `0/64` pass, scRMSD
min 6.08 Å / median 17.03 Å / max 29.65 Å (`glyco_binders/results/wave15_mb22_15b2_apo_scored.tsv`).
Pinning coordinates that the sequence does not fold into would seed Wave 16 from a structure that
does not exist.

**Action:** omit `--rescued-15b2-cif`. Recipe 16-C4 is opt-in and defaults to `None`, so simply not
passing it is sufficient — Tracks 16-A/16-B and Recipes 16-C1..C3 are unaffected. If a Sushi-4 lock
is wanted for Track 16-C, use the `099 T4_s4b` tier (`tier_099: str = "T4_s4b"`, `:1038`), which is
the default and is backed by validated intact-994 leads.

If 16-C4 is to be revived later, it needs: a `--rescued-15b2-chain` CLI flag defaulting to `Q`, an
assertion that the loaded chain's residue count equals the design length, and a source design that
actually passes the apo fold gate.

## Issue 2 — Wave 16 has no core-fucose gate, which is what killed Wave 15

`run_wave14b_5state_counterscreen` is imported as `cs5` at line 60 and **never referenced again** —
`grep -n "cs5"` returns exactly one line. So Wave 16 applies no 5-state counter-screen, and a search
for `core_fuc` / `core_cf` / stem handling in the file returns only unrelated `Path.stem` attributes.

This matters because core-fucose contact in a decoy state is the **dominant** Wave 15 blocker:
**37/45 candidates (82%)**, and **26/45 (58%)** on covalently intact models, i.e. real binding
behaviour rather than a model artifact. It is the project's pre-registered DOA mode #1.

Wave 16 may well be intrinsically better here, because it pins a natural Gal-reader motif whose
chemistry evolved to read terminal Gal rather than the stem — but that is a hypothesis, not a gate.
As written, Wave 16 can generate and promote candidates with the same stem-binding defect without
noticing it inside the wave.

**Action (pick one):**
- cheapest: run `argon_audit.py --check-round` plus the existing 5-state counter-screen on Wave 16
  output **before** any promotion or trimerization, and treat `core_fuc_c45 != 0` in any decoy state
  as a hard reject (this is already the Wave 15 gate's behaviour — just actually wire it in); or
- better: add core-Fuc proximity as **design pressure** during generation, scoping stem exclusion to
  `core_cf_chains` `C,D,E,F` (GlcNAc1–Fuc–GlcNAc2–BMA) per `W11-60`, so the wave stops producing
  stem binders rather than filtering them afterwards.

## Issue 3 — carry forward the two scoring pitfalls found today

Both are missing-data-as-measurement bugs and both can silently produce a confident wrong verdict
on Wave 16 output:

- **`W11-63`** (fixed in this session): `thickness_near_N_A` is anchored to terminal-Gal arm `N`,
  not the sequon Asn; glycoforms lacking arm `N` have no anchor. Now returns `None` plus a companion
  `thickness_anchor_arm`.
- **`W11-65`** (not yet fixed): an uncomputable scRMSD returns `None`, which
  `evaluate_stage0_apo_candidate` converts into `scrmsd_ok = False` — a guaranteed fail that is
  indistinguishable from a real fold failure. Track 16-A's apo pre-organization gate uses the same
  style of check, so **verify Track 16-A's design chain and residue counts before trusting its
  Stage-0 pass/fail numbers.**

## Also worth knowing before promoting anything from Wave 16

- **The Sushi-4 foot is where specificity has to come from, and it currently does not.** In Wave 15
  the only composition-matched selectivity test (N624 vs N523, identical A3G3F) showed the designs
  prefer **N523** (CH-π p=0.038, glycan BSA p=0.02, pLDDT p=0.00053), with N624 specificity resting
  entirely on steric exclusion by intact 994-aa Factor C. Only 6/45 had the foot inside the specified
  150–350 Å² polar window, and **all six** carried forbidden hydrophobic BSA (97–237 Å²). Track 16-B's
  "strictly polar `Sushi 4` hotspots `C_HOT`, 0 hydrophobic patches" is the right instinct — hold it
  to that quantitatively.
- **Filter `glycan_covalent_ok` before aggregating any Wave 16 statistic.** AF3 bond-tear rates in
  Wave 15 ran 14–56% by state. Prefer the top-ranked **covalently intact** diffusion sample over the
  top-ranked sample outright; 65% of torn models had an intact sibling already on disk
  (`glyco_binders/scripts/audit_af3_sample_covalent_rescue.py`).
- **Every round needs a positive and a negative control.** Wave 15 shipped with zero, which is why
  its 0/45 could not be attributed without this audit. The Circuit Breaker rule already requires it.

---

### Limits of this review

Read the module docstring, the Track 16-C recipe builder (`:1036-1300`), the CLI (`:2225-2310`) and
grepped the whole file for counter-screen / core-Fuc / 15b2 wiring. I did **not** execute Wave 16,
did not dry-run it, and did not read Tracks 16-A/16-B recipe construction line by line — so this is a
targeted risk review, not a full code audit. The `9/9 check_annotated_cif.py` clean and `8/8` pytest
results recorded in HANDOFF were not re-verified here.
