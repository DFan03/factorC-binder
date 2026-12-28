# Memory Map — what the project remembers, and which copy is authoritative

One fact, one owner. Every forgetting/hallucination incident traced on 2026-11-30 came
from one of three causes: a fact with two owners that drifted, a rule citing a lesson ID
no archive row defined, or a session whose context grew so large that earlier facts rotted
out of attention. This page fixes ownership; the tooling below enforces it.

## The six layers

| Layer | File (authoritative) | Owns | Who writes |
|---|---|---|---|
| 1. Goal anchor | `AGENTS.md` §"Immutable Project Goal" | The non-negotiable assay goal, canonical numbering, measured ground truth, DOA failure modes | PI only |
| 2. Binding rules | `~/.gemini/GEMINI.md` (global, all projects/machines) | Orchestration, model routing, login-node discipline, communication, Colab policy, context discipline | PI, or an agent recording a dated PI decision |
| 2b. Project rules | `AGENTS.md` + `CLAUDE.md` | Server paths, design rules (no Cys/Pro), dry-run gates, scientific circuit breaker, tool-dossier rule | same |
| 3. Lesson archive | `.agents/skills/factorc-design-lessons/references/incident_ledger.md (target-agnostic rows: ~/.gemini/skills/binder-design/references/incident_ledger.md)` (rows) + `anti_patterns.md` (8 root-cause buckets indexing those rows) | Every past failure, with evidence and the gate that now prevents it | `Platinum`/`Argon` after a post-mortem |
| 4. Current state | `docs/HANDOFF.md` **only** | What is running (PIDs, logs, run dirs), what is next, open decisions, dated PI decisions | every agent, before it stops |
| 5. Per-agent memory | `~/.gemini/agents/<role>/memory.md` | Role-local craft notes (≤2 KB each) | that specialist |
| 6. Transcripts | `~/.gemini/antigravity-cli/` | Raw session history; a *log*, never a source of truth | the CLI |

## Rules that keep it clean

1. **Never restate a rule in a second file.** If `AGENTS.md` needs a global rule, it links to
   `GEMINI.md` and summarises in one line. Two copies drift, and a drifted rule is worse than
   a missing one because both look authoritative. (This is how the `120s`-vs-`15min` idle-wake
   contradiction arose.)
2. **State lives in `docs/HANDOFF.md` and nowhere else.** `.claude/STATE.md` is a deprecated
   pointer — it once held a parallel copy and sat a week stale while reading as current.
   Keep the LIVE part (above `## Archive`) under 20 KB — `check_handoff_budget.py` reports the
   heaviest sections. The old "80 lines" rule was retired 2026-11-30: no PI decision stood behind
   it and dense lines made line-count a poor proxy for scannability. Move FINISHED blocks below
   `## Archive` or out to their own dated report with a pointer; never delete science to hit a
   number.
3. **Never cite a lesson ID you have not written.** A rule citing `W11-xx` with no ledger row
   is an invitation to confabulate its basis. Write the row first, then cite it.
4. **A lesson is only findable if it is bucketed.** A ledger row in no `anti_patterns.md`
   bucket is invisible to the root-cause lookup path, which is how lessons get re-learned.
5. **Context discipline is memory discipline.** A session at `>40%` context measurably rots
   earlier facts (`GEMINI.md` cites 20–50%). The cap in `.agents/scripts/session_cap.py` is
   therefore an anti-forgetting mechanism, not just a cost control: it forces a written
   handoff while the facts are still in attention.
6. **Nothing in this project is confidential** (user decision 2026-11-30, superseding every
   earlier privacy rule — those existed for an untrusted cloud server that is gone). MS numbers,
   sequences, structures, server address and location may live in repo text, docs, commits and
   external services. Weights and bulk outputs stay out of git for size only. The sole remaining
   restraint is not destroying another user's running job on the shared box.

## Adding a lesson (the only correct order)

1. Append a row to `incident_ledger.md`: ID, date, wave/context, failure mode, **quantitative
   evidence**, root cause, the permanent fix/gate.
2. Add that ID to the matching bucket in `anti_patterns.md` (bucket choice is a scientific
   judgement — `Platinum`, not a flash worker).
3. Update the relevant `SKILL.md` gate if the lesson changes a gate.
4. Run `python3 scripts/check_memory_integrity.py --write-appendix` — it corrects advertised
   counts, regenerates the archive-gap appendix, and fails while any cited ID is undefined or
   any row is unbucketed.
5. `gemini-sync` (automatic within 30s) propagates to the other machine.

## Verification

```bash
python3 scripts/check_memory_integrity.py        # read-only; exit 1 on any gap
python3 scripts/check_memory_integrity.py --write-appendix   # self-heal bookkeeping
python3 ~/.gemini/skills/hydrogen-documentator/tools/check_handoff_budget.py docs/HANDOFF.md
tokens                                           # token/context spend per day and session
```

Every new session is briefed automatically: the `SessionStart` hook injects the current list
of orphan-cited and unbucketed IDs, so an agent is told what it must *not* reconstruct before
it starts work.
