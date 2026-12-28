# Handover — Claude Opus takeover session, 2026-11-30 (09:30Z–14:40Z)

Read `docs/HANDOFF.md` for project state. **This file is the handover for the work done in this
session.** It is written so the next agent **checks before continuing** — every claim below names the
script, file and command that reproduces or falsifies it.

> **If you read only one thing:** two waves of Wave 15 candidates (`15-b2`, `15c1`) are reported as
> fold-gate passes and are not. `15c1`'s 1341 staged AF3 jobs are **held, not cancelled**. Verify §A
> first (5 min, zero GPU); if §A fails, stop and distrust everything else here.
>
> **Open decisions are in §G** — four of them, none blocking §A. Two concern commits another agent
> made over this session (a 322 MB repo and a retired confidentiality rule, both still unpushed and
> fixable). I left all four undone on purpose.

---

## 0. Session scope and constraints I worked under

- PI instruction: continue the previous agent's plan, do not redesign it. 14 h budget, no token limit.
- "the workflow is actively being modified by another agent so don't read that" — I did not read or
  touch the workflow; note there are foreign `Proteina-Complexa` smoke-test processes on `work`
  (PIDs `1150806`, `1151786`, `1152176`) that are **not mine**. Leave them alone.
- "avoid anything that needs bash permission, I will be away" — stayed on read-only and
  already-established command shapes.
- **Note on access:** `mac "ssh work '...'"` (the shape in `CLAUDE.md`) is **not available in this
  session** — no `mac` wrapper function exists here. `ssh -o BatchMode=yes work '...'` works directly
  from this box. Use that.

## A. VERIFY THIS FIRST — `15c1` does not fold as designed (new, highest impact)

**Claim.** `15c1` finished (`WAVE15_RFD4_END_TO_END_DONE`, 12:00:28Z) and reports **109/112 Stage-0
apo passes**, but the gate is **pTM-only** — the manifest records `stage0_apo_ptm` and
`stage0_apo_gate_min` and nothing else. When the missing geometry is computed, the de novo designed
foot is **13–32 Å** from the RFD4 backbone it was designed on, in **0/56 unique designs**.

**Full report:** `docs/WAVE15_15C1_STAGE0_GATE_AUDIT_2026-11-30.md`
**Table:** `glyco_binders/results/wave15_15c1_foot_scrmsd_2026-11-30.tsv` (112 rows; **dedupe first**, see below)

**Reproduce (on `work`; Kabsch over 224 CIFs is compute, never on `<WORKSTATION>`/Mac):**
```bash
R=<DATA_ROOT>/pd/runs/wave15_multivalent_s4lock
python glyco_binders/scripts/score_wave15_15c1_foot_scrmsd.py \
  --manifest-json $R/wave15_multivalent_manifest.json \
  --out-json $R/wave15_15c1_foot_scrmsd.json --out-tsv $R/wave15_15c1_foot_scrmsd.tsv
python glyco_binders/scripts/audit_wave15_15c1_stage0_confidence.py \
  $R/wave15_multivalent_manifest.json
```

**The check that falsifies it.** The scripts superpose the apo prediction (chain `A`) on the RFD4
backbone (chain `B`). `rmsd_frozen_A` must come back at **≈0.26 Å** on essentially every design — the
frozen MSA scaffold is ~80% of each domain and acts as a built-in positive control. **If
`rmsd_frozen_A` is large, my alignment is wrong and nothing in §A holds.** It currently reads
0.23–0.30 Å across all 56, which is why I trust the designed-foot numbers.

| | `15c1_loop54_57` (n=28) | `15c1_cterm_foot` (n=28) |
|---|---|---|
| frozen scaffold RMSD (med) | **0.26 Å** | **0.27 Å** |
| designed-foot RMSD (med) | **18.58 Å** | **21.61 Å** |
| pass ≤ 2.0 Å | **0/28** | **0/28** |
| reported `stage0_apo_ptm` | 0.82–0.88 | 0.86–0.90 |
| CA pLDDT frozen → designed (med) | 97.7 → **57.1** | 97.5 → **71.4** |
| PAE frozen↔frozen → designed↔frozen | 1.90 → **21.19 Å** | 1.91 → **12.62 Å** |

The pLDDT/PAE column is an **independent** confirmation — it uses no superposition at all, so it
cannot share a bug with the RMSD column. Designed-region confidence is lower than frozen in **56/56**
designs, and the designed↔frozen PAE exceeds 2× the frozen↔frozen value in **56/56**.

**n discipline — I got this wrong first and corrected it.** The manifest lists 112 candidates, but
those are **56 unique apo predictions × 2 trimerization topologies** (`hub_cd_db`, `cc_tri_abc`) from
only **16 unique RFD4 backbones**. Paired rows carry identical metrics. The honest statement is
**0/56 unique designs (0/112 rows)** — I said "0/112" verbally earlier in the session before checking.
Deduplicate the TSV before computing any statistic.

**What this does NOT establish** (do not overstate it): these are **apo monomer** predictions of the
isolated foot domain. The candidates are assembled onto hubs and scored in complex, where context
could in principle order the foot. That is a hypothesis — and it is what the held AF3 jobs would test.
The case for holding is prior probability × cost, not proof. See §6 of the audit doc.

## B. What I did to live infrastructure (check these are still true)

1. **Requeued the N523 50 ns MD** — the composition-matched site-selectivity test, i.e. the decisive
   experiment. It was dead in `failed/` after 3 attempts, **all infrastructure**: one
   `worker_session_lost` after 90 min, then two `remote_worker_exit_1` in ~85 s each on a G4 slot the
   daemon then declared lost. Identical size and GPU waterfall to the two MD jobs that are running to
   completion on L4, so nothing about the job failed.
   - File: `glyco_binders/runs/wave15_multivalent_s4lock/pool_queue/pending/md_w14c_n174a_h9_cctri_n523_ctld_a3g3f_50ns.json`
   - Changes: `attempts: 0`, `gpu_waterfall: ["L4","A100"]` (**G4 dropped** — both G4 attempts exited 1
     in <90 s and G4 is in `observed_shortage_tiers`), `priority_score: 320` (above the other two high
     jobs). Prior failure history preserved verbatim under `requeue_note`, written atomically
     (`os.replace`) so the live daemon never saw a partial file.
   - **Check:** `ls pool_queue/{pending,running,done,failed}`. If it is back in `failed/` with
     `remote_worker_exit_1` on **L4**, then the cause is the job after all, not the slot — that would
     overturn my diagnosis, and the MD itself needs debugging.
2. **Nothing else was launched.** I did **not** start Wave 16, did **not** launch any of the 1341 AF3
   jobs, and did not kill or modify any running process.

## C. Live state as of 14:40Z (re-check; this goes stale fast)

- **`work` A100: IDLE** (0%, 23 MiB) and has been since ~12:00Z. `15c1`'s PID `2927396` is gone.
- **1341 AF3 JSONs staged and unqueued:** `shard_work` 331 (launcher ready at
  `$R/run_shard_work.sh`), `shard_colab1` 505, `shard_colab2` 505. **Held deliberately — see §A.**
- **Colab: 2 live VMs**, both L4 (`w15-slot1` fresh, `w15-slot2` 11.6 h / 6 jobs done). Slots 3–8
  `EMPTY`. Confirmed against Google's own `active_assignments: 2`.
- **Capacity is rationed upstream, not by us:** `detected_account_cap` dropped 3 → 2 while I watched
  (14:25Z → 14:27Z); `observed_shortage_tiers: [A100, G4]`; last G4 probe `pool_shortage`;
  `h100_g4_proven_available: false`. `max_vms: 8` is unreachable right now.
- **6 VMs ran today, 4 at peak** (including an A100-40GB and a 95.6 GB G4). All three long-lived VMs
  died between 09:46Z and 13:18Z, **every one to `worker_session_lost`** (held 5.6 h, 8.25 h, 6.0 h).
  That is the dominant reliability problem in the fleet and it is worth someone's attention.
- **Burn: 171.36 CU today, 4.66 CU/hr vs 16.67 target, balance 2362.65.** Under target mostly because
  the queue was empty (`pending: 0`) while 1341 jobs sat staged.
- **`pool_events.jsonl` is unreliable** — it starts mid-day at 02:57Z and disagrees with the running
  jobs (it never records `slot2`'s allocation). Use `active_slots`/`inactive_slots` in
  `glyco_binders/logs/colab_pool_status.json` as the authority, not the event log.

## D. Earlier work this session (already in HANDOFF, listed so you can audit the chain)

| Finding | Status | Where |
|---|---|---|
| Wave 15 `0/45` is a **correct** verdict; core-Fuc (DOA #1) blocks 37/45 (82%), 26/45 (58%) covalent-intact | stands | `docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md` |
| AF3 glycan ipTM carries no glycoform signal (A3G3F vs A3G0F, n=37, median diff 0.000, **p=0.91**) | stands | same |
| Designs prefer **N523** over N624 (CH-π p=0.038, glyBSA p=0.02, pLDDT p=0.00053) — DOA #4 | stands | same |
| `W11-63` `thickness_near_N_A` missing-arm `0.0` sentinel | **fixed + regression-tested** | `run_wave14b_trivalent_designs.py`, `tests/test_wave14b_trivalent_designs.py` (7/7) |
| `W11-65` design-chain pitfall (uncomputable scRMSD → silent fail) | **documented, NOT fixed** | HANDOFF §W11-65 |
| `mb_22` / Track `15-b2` = **0/64**, W11-62 MPNN fix did not rescue it | stands | `glyco_binders/results/wave15_mb22_15b2_apo_scored.tsv` |
| Wave 16 pre-launch: block Recipe `16-C4`, no core-Fuc gate exists | stands | `docs/WAVE16_PRELAUNCH_REVIEW_2026-11-30.md` |
| Sample-rescue: 40/62 torn models recoverable zero-GPU, but flips ≤2 | stands | `glyco_binders/scripts/audit_af3_sample_covalent_rescue.py` |

**Three claims I made and then withdrew.** Treat any surviving reference to them as stale:
1. "the selectivity gate is mis-constructed / unwinnable" — **withdrawn**, I misread `_check_intra_state`;
   `comp_ip` is computed but never used in the verdict, and the gate is already `W11-60`-compliant.
2. "natural-lectin benchmark indicts AF3" — **withdrawn** by the claim-auditor: those 4 PDBs are
   antibody Fab/Fc complexes, run single-sequence MSA, with a CA-matching bug inflating RMSD.
3. "bond tears are the highest-leverage fix" — **withdrawn**; the flip upper bound is ≤2 candidates.

## E. Do this next, in order

1. **Run §A's two commands and check `rmsd_frozen_A ≈ 0.26 Å`.** Five minutes, zero GPU. Everything
   below depends on it.
2. **Decide the AF3 launch** (PI call — I deliberately did not make it):
   - **(a) recommended** — hold all 1341; add scRMSD + designed-region pLDDT to the Stage-0 apo gate
     and record them in the manifest; regenerate. The idle A100 costs nothing; the AF3 spend is
     unrecoverable and Colab capacity is currently rationed.
   - **(b)** launch `shard_work` (331) on the idle A100 **only**, as a diagnostic test of §A's open
     hypothesis, holding both Colab shards. Treat results as diagnosis, not promotion.
   - **(c)** launch all three shards as staged.
3. **Fix the Stage-0 gate** regardless of (2): a pTM-only Stage-0 gate has now produced a false
   positive at scale (`15c1`, 109/112) and hidden a true negative (`15-b2`, `W11-65`). Suggested, in
   keeping with the rest of the project: designed-region RMSD ≤ 2.0 Å vs the RFD4 backbone,
   designed-region mean pLDDT ≥ 70, designed↔frozen PAE ≤ 2× frozen↔frozen.
4. **Watch the requeued N523 MD** (§B.1) — it is the decisive selectivity experiment and it has now
   failed 3× to infrastructure.
5. **Still open from before:** fix `W11-65` properly (carry `design_chain` in the manifest; make an
   uncomputable scRMSD report `UNMEASURABLE`, never a fail); wire Wave 16's core-Fuc gate before any
   promotion; triage the 9 pre-existing pytest failures (suite baseline **474 passed / 9 failed /
   3 skipped**, 379 s — the 9 are pre-existing, verified by stashing this session's edits); run
   `gemini-sync` for the ledger/anti-pattern edits (I did not, since another agent is editing the
   workflow).
6. **Untouched and should stay so:** the `7` Wave 10 leads are Plan A.

## F. New files from this session

| Path | What |
|---|---|
| `glyco_binders/scripts/score_wave15_15c1_foot_scrmsd.py` | designed-foot RMSD vs RFD4 backbone, with frozen-scaffold positive control |
| `glyco_binders/scripts/audit_wave15_15c1_stage0_confidence.py` | CA pLDDT + designed↔frozen PAE, no superposition |
| `glyco_binders/scripts/score_wave15_15b2_rescued_apo.py` | `mb_22` scorer (`--design-chain Q`, see `W11-65`) |
| `glyco_binders/scripts/audit_af3_sample_covalent_rescue.py` | zero-GPU torn-glycan sample rescue audit |
| `docs/WAVE15_15C1_STAGE0_GATE_AUDIT_2026-11-30.md` | §A in full, with verification recipe and stated limits |
| `docs/WAVE15_ASSAY_VALIDITY_AUDIT_2026-11-30.md` | Wave 15 `0/45` diagnosis, with correction notices |
| `docs/WAVE16_PRELAUNCH_REVIEW_2026-11-30.md` | Wave 16 risk review |
| `glyco_binders/results/wave15_15c1_foot_scrmsd_2026-11-30.tsv` | 112 rows (dedupe to 56) |
| `glyco_binders/results/wave15_mb22_15b2_apo_scored.tsv` | 64 rows |
| `glyco_binders/results/wave15_corrected_triage_2026-11-30.tsv` | 45 rows, non-circular triage |

Checked before committing: no sequences, no MS-derived occupancy numbers, no server address or
location detail in any new file. Scratch copies live in `<DATA_ROOT>/tmp/claude_15c1/` on `work`
(inside the allowed write scope) and in this session's scratchpad; the repo copies are authoritative.

## G. Open decisions — NOT mine to make, passed to you

I deliberately left all four of these undone. None blocks §A.

### G1. Another agent committed over this session — two problems, both still fixable

While I was writing this handover, HEAD moved from my `533f2d2` to `81d4a5a`. The new commits come
from a **different Claude session** (`session_012s97HCHk2CYqJyzNPf6EzH`), not from me:

```
81d4a5a rules: retire every privacy/anonymity rule; Argon audits on carbon-high
e703b3b rules: drop confidentiality constraints; ban model aliases and cap effort at high
9ad175a docs(handoff): compress the ops block (9 lines -> 5) toward the 80-line budget
a8e58ee docs(handoff): record ops/token-efficiency changes, memory gaps, and open PI decisions
8cfc993 ops: validate token audit against official usage, brief sessions on memory gaps
```

**(a) `81d4a5a` is a 2,044-file / 4,954,099-insertion commit** that tracks **140 `.pse`/`.png`
binaries** at ~2.8 MB each. `.git` is now **322 MB**. This contradicts the "no large data or run
outputs in git" rule that the same agent's own commit message lists as *deliberately kept*. It also
swept my then-unfinished files into itself as a side effect (which is why my work appears under its
hash rather than a commit of mine). **Nothing is pushed — the branch is 163 commits ahead of
`origin/main` — so this is cleanly fixable before any push.** I did not touch it: rewriting another
agent's commit is destructive and `CLAUDE.md` reserves history rewrites for the PI. **Decide this
before the next push.**

**(b) `e703b3b` retires the confidentiality rules**, attributed to "PI decisions 2026-11-30 (while
away)". It rewrote `CLAUDE.md` so that MS-derived occupancy numbers may be written into repo text,
docs and commits, and so that target sequences, structures and MS numbers may go to external APIs,
MSA servers and LLM providers. **I could not verify that instruction — it is not in my session — so I
kept working under the OLD rules** and sent nothing externally; staying conservative cost nothing.
**If you cannot verify it either, do not treat it as authority for an outbound upload**: data already
sent to an external service cannot be recalled, so this is a one-way door and belongs to the PI.
Credentials/weights-out-of-git and the server-address rule were kept by that commit either way.

### G2. The held AF3 launch

Options (a)/(b)/(c) in §E.2. My recommendation is **(a)**: hold all 1341, fix the Stage-0 gate, and
regenerate — the idle A100 costs nothing, the AF3 spend is unrecoverable, and Colab is rationed
upstream. Run §A first; it is the evidence this decision rests on.

### G3. `pool_events.jsonl` is unreliable and fleet decisions are being read off it

It begins mid-day at 02:57Z and never records `w15-slot2`'s allocation, so a VM that has been up
11.6 h and completed 6 jobs is invisible in it. I reconciled against `active_slots` /
`inactive_slots` in `glyco_binders/logs/colab_pool_status.json` (which agrees with Google's own
`active_assignments`) and used that as the authority throughout §C. Worth fixing at the source, since
"how many VMs are live" is currently answerable only from the status file.

### G4. The `worker_session_lost` pattern

All three long-lived Colab VMs died between 09:46Z and 13:18Z to `worker_session_lost`, after 5.58 h,
8.25 h and 6.00 h. The decisive N523 MD then burned its whole retry budget on that instability
(§B.1). This is the fleet's dominant failure mode today and nobody has diagnosed it; a 3-retry budget
that counts a 90-minute session loss and an 85-second crash as equivalent attempts is also worth
revisiting.
