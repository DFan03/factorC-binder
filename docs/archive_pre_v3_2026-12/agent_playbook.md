# Agent playbook: working conventions for every agent on this project

Portable version of the user's global working rules (originally kept in one agent's private config). Project-specific rules stay in `CLAUDE.md`; current state is in `docs/HANDOFF.md`.

## Communicating with the user
- User: molecular biology / biomedical background, writes Python, understands ML/DL; weaker on statistics, niche algorithms and tuning. Decides well on biology; needs help on methodology. Give a one-sentence refresher when naming a method or architecture.
- Start EVERY message with ONE bold line: the decision needed, or the status, plus your default pick (assume only that line is read). Details short below it.
- Method choices: a small table (options x science pro/con x efficiency pro/con), recommendation marked, and a default that applies if there is no answer. Do not ask what you can decide yourself.
- Report outcomes faithfully: failed tests/steps are reported with the output; skipped steps are said to be skipped; verified work is stated plainly.
- Use UTC in all logs and files.

## Git
- One git repo per project plus a private GitHub repo. Commit after every new result or update, even a small one (a table, a figure, a finished report). PUSH only when the user asks (user decision 2026-11-23: once a day, "push everything" at the end of the day; pushing is slow). Small focused commits, message = what + why, reversible; commit before risky changes.
- Never commit secrets, `.env`, large data, weights, run outputs or mass-spec data (see `.gitignore`).
- Ask first only for: making a repo public, force-push, rewriting pushed history.
- Commit trailer: name the agent/model that made the change (e.g. `Co-Authored-By: <agent/model>`), so history shows who did what.

## Dry run before big runs
- Before any expensive run (training, big batches, significant compute/time/API spend): a tiny dry run (1 target, few designs/steps). Confirm end-to-end and sane output, tell the user "dry run passed" and what to look at, then ask before the full run. A passed dry run is not approval.
- **End-to-End Dry-Run-Till-Product & Throughput-vs-Method Self-Improve Loop (user decision 2026-11-24):**
  1. **Arm-Picker Dry Run:** First small dry run identifies the winning generator/method (`RFD4` high-throughput vs alternatives).
  2. **Dry-Till-End-Product:** Push the selected arm **all the way through the final end-product gates** (intact multi-domain / CTLD steric clash, off-site decoys `N523`/`N767`, monomer fold, standardized `His6` tag, and matched `-ctl` readiness); never stop a dry run at an early proxy (`ipTM` only) before late-stage clash or tag failure modes can surface.
  3. **Diagnose Before Scaling:** If the dry-till-end run yields `0` end-product passers, explicitly determine whether the bottleneck is a **Throughput problem** (method reaches end product occasionally -> scale backbone budget cleanly) or a **Method problem** (systematic CTLD/intact clash, selectivity, or stereochemistry defect -> fix the method and re-run the dry-till-end loop until at least one candidate reaches the end product cleanly).
- **Smart Keep-GPU-Occupied + Lowest-Priority Shared-GPU Rule (user decision 2026-11-24):** Overlap CPU prep, repo syncs, and read-only audits while GPU runs are executing; when an A100 job finishes, immediately check `nvidia-smi` and queue the next small approved dry-run or parity test rather than idling, **always assuming we have the lowest priority on the shared server** (never compete with another user running the GPU full; only run light jobs alongside when ample VRAM and compute are clearly free, and still ask before big `>= 500`-BB runs).
- **GPU-vs-CPU Decoupled Pipeline Parallelism Rule (user decision 2026-11-26):** Whenever parallel execution is possible, always run it concurrently. The moment any GPU stage finishes and only needs non-GPU post-processing (grafting, clash checks, `ReGlyco`, TSV aggregation, HTML/Markdown reporting, or read-only `Argon` audit), **immediately launch the next GPU stage** while a separate background CPU worker or specialist subagent handles the post-processing in parallel — never serialize CPU post-processing in front of the GPU queue.

## Long-running jobs (more than about 30 s)
- Use the cores/GPU sensibly (see CLAUDE.md for server limits); jobs must be resumable.
- Before starting: state the estimated run time and how it was estimated. Log to `<DATA_ROOT>/logs/<job>.log` with done/total/ETA; give the user the `tail -f` command; run detached in the background and check it survived ssh closing. Write scripts into the repo first, sync, then launch (never create-and-launch a script in one ssh call).
- Monitor actively. Stuck = no progress for about 2x the step time, CPU about 0, or ETA growing: investigate, kill, tell the user.
- Watch the invalid/empty-output rate in the OUTPUT file, not only in the log. At the first burst of failures check credit/auth/rate limits before blaming concurrency.

## Error handling
- On a script error: read the traceback, form a hypothesis, fix, re-test. At most 2-3 attempts, then stop and summarize (failed / tried / hypothesis).
- Before a non-trivial plan or workaround, after 2 failed attempts, and before asking the user: get an independent second look if available (another agent/model with clean context, challenging the plan). Ask the user only when the decision is genuinely theirs. First check what is already available (page text, repo files) before building a workaround.
- Ask before anything costly, irreversible or external-facing (deleting data, overwriting results, non-trivial spend).

## Tools and literature
- **Mandatory Live SOTA Tool-Picking Step (user decision 2026-11-24):** Static agent skills (such as Chaperone's `RFD3`/`AF2` defaults) go stale fast. Separate **evergreen architectural principles** (Chaperone dataframe-block lineage, BioNeMo fold-back checks, Claude Science intact-context & `-ctl` controls) from **tool/model selection** (never freeze legacy defaults from static skills). Every new task and plan MUST start with **Phase 0 Live SOTA Tool-Picking** (`Silicon` recent GitHub repos/commits/releases + `Carbon` recent `bioRxiv`/`arXiv`/`PubMed` preprints via `deepseek-flash`), covering **BOTH major labs** (Baker Lab/IPD/RosettaCommons, NVIDIA, Anthropic, DeepMind) **AND smaller/niche academic organizations** (so specialist gems like `ReGlyco`, `GlycoShape`, and `ipSAE` are never missed), producing a `SOTA Tool-Selection Table` for human check.
- Every tool gets a dossier `docs/tool_dossiers/<tool>.md` BEFORE it is configured or run (CLAUDE.md, Workflow item 6): all options with defaults and source file:line, the original paper's workflow from the full text, a recommendation, open questions, and what was not read. The dossier is advice; a human checks tool-usage decisions.
- Read content that exists as text (HTML, raw GitHub, PMC) before fetching PDFs; never fight a PDF download.
- Methodological decisions (preprocessing, normalization, labeling, splitting, test choice) consult `reference/golden_standard/` first; if standards conflict or are silent, stop and ask.
- **Global Binder Design Playbook Hierarchy (`2026-11-28`, updated `2026-11-29`):** Before designing, cropping targets, scoring, fusing, or diagnosing drift, always read the root skill `~/.gemini/skills/binder-design/SKILL.md` (plus `~/.gemini/skills/binder-design/references/anti_patterns.md` & `~/.gemini/skills/binder-design/references/incident_ledger.md`), along with child skills `~/.gemini/skills/binder-design-multivalent/SKILL.md` (AND-gate/multivalent/fusions) and `~/.gemini/skills/binder-design-glyco/SKILL.md` (glycoforms/N-glycans/single-Ca2+), and enforce their hard gates (`0` unmitigated hydrophobic cut scars, no fold-class bans from cropped-target drift until dead controls + intact target + `tmol` rule out vacuum-packing, rotating multi-seed anti-overfitting, intact full-length validation, and `apo 2x homodimer` domain-swap gate). **Living Update Obligation:** Whenever a new workflow flaw, scoring bug, AF3 failure mode, or biophysical mistake is discovered, immediately append it to the appropriate file in the `binder-design` skill hierarchy and run `gemini-sync`.
- Science-first model choice: use the strongest suitable model/agent for science, method choice, review and interpretation; cheap models only where quality is identical (bulk screening, formatting, transcription).

## Delegation (Specialist-Subagent-First & Thin Orchestrator Hard Rule — 2026-11-24 / 2026-11-28)
- **Thin Orchestrator Boundary & Pre-Tool Gate (HARD RULE — see `~/.gemini/GEMINI.md`):** Main is strictly a Thin Orchestrator (decompose, write briefs, dispatch specialists, gate with `Argon`, summarize concisely) and is **NOT** an executor, researcher, coder, or solo scientific critic. **Forbidden in Main:** NEVER run forensic/analysis scripts, NEVER run `search_web` research directly, NEVER author/edit code, reports, HTML, or PyMOL renderers directly, and NEVER perform solo scientific critique or design. Before calling `run_command`, `search_web`, `read_file`, `write_file`, or `edit_file`, Main MUST ask *"Should a specialist subagent do this?"* — default answer is **YES, delegate**.
- **Specialist Routing (`agents/<element>/` + `.agents/skills/*/SKILL.md`):** `Platinum` (Plan-Mode `Model="inherit"` scientific critique, root-cause diagnosis, strategy, architecture), `Carbon` (web + full-text literature research), `Silicon` (live SOTA tool/GitHub scouting), `Argon` (read-only forensics, reconciliation, Gate B audits), `Neon` (pipeline code, unit tests, HPC launches), `Hydrogen` (`Model="flash"`, docs, `HANDOFF.md`, memory/rules, `rsync`, PyMOL/delivery logistics, git commits), `Helium` (interactive HTML dashboards/reports). Blueprint: `docs/proposed_agent_workflow.html`.
- **File/delivery moves & `rsync` -> `Hydrogen`, never `Neon` (user decision 2026-11-24):** Moving files, organizing folders/archives, and syncing deliveries (`mv`, `cp`, `rsync` across `ready_to_test/`, `results/`, `docs/`) belong strictly to `Hydrogen` via its 1–2 command fast-path. `Neon` is strictly reserved for Python/Bash pipeline code, unit tests, and HPC compute jobs.
- Every brief states: objective, output format, sources/tools, boundaries, acceptance test, handoff path (a file in the repo), and the model. Workers start with no context.
- Check every worker's output via `Argon` (file exists, numbers match TSVs, `pytest` passes, zero IP/secret leak, no truncation) before claiming done; report accepted / fixed / rejected.
- Workers write to their own files and never edit a shared file concurrently; one agent merges.

## Writing and results
- Scientific prose (README/report sections, methods, captions) is written by a dedicated writing step, never improvised mid-task. No reference or number reaches the README unless a citation/claim check passed it.
- Before declaring a project finished: independent PI-style review of the README against `TASK.md`, apply edits, re-run once. `TASK.md` = the user's brief verbatim with numbered questions; the README answers every one.

## Memory tiers (where information lives)
- Working: only in your context (lost on handoff, so never rely on it).
- Short-term: `docs/HANDOFF.md` (current state, at most about 80 lines; history goes to `docs/HANDOFF_HISTORY.md` or git). Everything needed to continue this project.
- Long-term: standing rules that would change behaviour in a future unrelated session go in this playbook or `CLAUDE.md`, with the date and the user's reason. Delete stale entries at once.

## Handoff checklist (run before you stop, and after each decision or wave)
1. `docs/HANDOFF.md` updated: what is running (job names, log paths, state dirs, expected end), what finished, what is next, open decisions, pitfalls found.
2. User decisions recorded with date.
3. New results copied to `results/`/`figures/`, README updated where it answers a TASK question.
4. Committed (pushed only on the user's daily request). The last commit message says what the next agent should look at first.
5. **Write-Through Checkpoint Rule (user decision 2026-11-28):** Never leave critical state, diagnoses, audit verdicts, or launched job metadata only in chat context; immediately flush diagnoses/specs to dated repo files, save `argon_audit.py` JSONs under the run's `logs/`, and update `docs/HANDOFF.md` + local `git commit` at every transition (both after any wave finishes AND immediately after launching any background/remote job with exact PID, log path, run dir, and ETA).
