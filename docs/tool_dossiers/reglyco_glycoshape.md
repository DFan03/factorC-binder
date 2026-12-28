# Re-Glyco / GlycoShape dossier (N-glycan blocking score for N624 binders)

**STATUS: SUGGESTION, written by a Sonnet agent from public sources only, NOT yet human-checked. Nothing was installed or run. Decision line: use the native Rust `reglyco` CLI (not the web page, not the 2024 Python/web Re-Glyco) in `ensemble` mode with the protein FIXED (no `--rotamers`/`--move-sidechains`), on the whole complex PDB (target + binder), with a Level-1 glycan bundle pre-fetched into a local cache and run with `--offline`; turn the result into a SCORE (never a hard filter) by comparing the ensemble acceptance rate with binder vs without binder (section 4). Two blockers to check first: glibc of the prebuilt binary (2.35) vs the server (2.31), and whether the server can reach glycoshape.org / crates.io.**

Paper: Ives et al. 2024, Nature Methods 21(11):2117-2127, PMID 39402214, DOI 10.1038/s41592-024-02464-7 (metadata from PubMed; in lit-kb as `ives2024glycoshape`).

## 0. What it is
- GlycoShape GDB: MD-derived glycan conformer ensembles (GLYCAM06j, 500 ns replicas, about 1 ms cumulative), clustered; each cluster has a population weight. Quote: "counts 534 unique glycans" (paper text, grep-verified).
- Re-Glyco: grafts a glycan on an Asn of a given protein by searching the Asn-GlcNAc phi/psi (genetic algorithm, protein fixed) so that no glycan atom clashes. 2024 paper clash rule: "clashes counted within a minimum threshold value set to 1.7 Å".
- Current code (2026) is a Rust workspace "ReGlyco" v0.2.3 (GitHub, cloned and read), subcommands build / ensemble / search / relax / refine / scan / validate / density / saxs / login. The Colab notebook GlycoShape-Resources `ReGlyco_Binder_Design_filter.ipynb` is a binder-design filter very close to our use case (Pass / Borderline / Fail per site).

## 1. Code level
**Run route (one line):** download the prebuilt `reglyco-VERSION-linux-x86_64` release binary (+ `.sha256`) to <DATA_ROOT> (GitHub ~75 KB/s: fetch on the Mac and copy, or pip-free single file), OR `cargo install reglyco --locked` (needs Rust toolchain; crates.io mirror availability not checked). Binary is built on ubuntu-22.04 (.github/workflows/release.yml:37; docs/release.md:91-96 say glibc 2.35 or older); server is Ubuntu 20.04 (glibc 2.31) per my notes, so the prebuilt binary may not start. Fallback: build from source on the server (not tested).

**Web-only vs CLI:** CLI exists and is the primary tool now. Web (glycoshape.org) is only needed to look up glycan IDs and download bundles. It is an SPA; I could not list a bulk-download endpoint (the `/api/available_glycans` guess returned 404). DB size and bulk download: NOT determined. The GitHub repo `GlycoShape` is 177 MB on disk (scripts, test data), which is not the DB.

**Offline:** `--offline` plus `--cache DIR` (default `.reglyco-cache`) holding pre-fetched `{hash}.pdb`/`.json` (cache_key crates/reglyco-ensemble/src/lib.rs:766), or point `--attach A:624=/path/to/bundle` at a local bundle dir (`ensemble.pdb`, multi-MODEL, plus `data.json` with cluster weights; loader lib.rs:178-330). API fetch code lib.rs:590-680 (`/api/structure/...`, `/api/glycan/...`).

**Licence (record):**
| item | licence | source |
|---|---|---|
| ReGlyco code | AGPL-3.0-only, plus separate commercial licence | Cargo.toml, COMMERCIAL-LICENSE.md |
| GlycoShape data Level 1 (public default) | CC BY 4.0, commercial use allowed with attribution | glycoshape.org front-end bundle strings |
| Level 2 | CC BY-NC-ND 4.0, login/approval, no ML training/evaluation without written permission, no redistribution | README.md "GlycoShape data access" |
| Level 3 | private | CLI help |
| GlycoShape GitHub repo | CC BY-NC-ND 4.0 (LICENSE file) | repo |
| Colab notebook | text says "academic and research use" | nb lines ~2150 |
The project states non-commercial use is OK; still, we are inside a company: AGPL only bites on network-service distribution, but the notebook text and Level 2 terms say academic/research. Use Level 1 only. Human must confirm with legal. [UNVERIFIED: licence strings from the JS bundle, not the legal pages.]

**Glycan types:** high-mannose, complex, hybrid N-glycans and O-glycans exist in the DB; glycans are named by GlyTouCan ID (G-number, e.g. G00028MO as used in README examples; the notebook default scan glycan is G14843DJ, crates/reglyco-cli/src/lib.rs:360). I did NOT map G-IDs to Man5/Man9/A2G2S2 etc.; human to pick from the glycoshape.org browser. Anomer default `beta` (lib.rs:284), `--level` default `1` (lib.rs:290).

**Input:** `--protein` = local PDB (lib.rs:~191). Chains: the whole file is read as "protein". The notebook feeds the whole complex (binder chain included) and `--attach CHAIN:RESI=GLYCAN`. Code-level proof that non-target chains count as clash partners: NOT found separately (protein atoms have no hydrogens, chain field not used in the scorer, prepared.rs ~570); notebook behaviour implies yes. Test on one complex before trusting.

**Options (ensemble and build, from crates/reglyco-cli/src/lib.rs; line = the `#[arg]` line):**
| name | type | default | meaning | source | suggested value [SUGGESTION] | conf. |
|---|---|---|---|---|---|---|
| `--protein` | path | none | local protein PDB | lib.rs:~191 | complex PDB | high |
| `--attach` | CHAIN:RESI=GLYCAN or bundle path, repeatable | none | glycan at site | lib.rs:~218 | `A:624=<id or path>` (chain letter to check) | high |
| `--frames` | int | 50 | frames to return (ensemble) | lib.rs:220 | 200 (paper uses 200 MD frames) | med |
| `--chains` | int | 4 | fallback MH chains | lib.rs:224 | default | low |
| `--burn-in-sweeps` | int | 250 | fallback burn-in | lib.rs:227 | default | low |
| `--thinning-accepted` | int | 50 | fallback thinning | lib.rs:230 | default | low |
| `--calculate-sasa` / `--calculate-hotspots` | flag | off | SASA maps / binder-design mask | lib.rs:234-243 | optional | low |
| `--seed` | u64 | 0 | RNG seed | lib.rs:243 | run 3 seeds | med |
| `--search-budget` | auto/manual | unset | GA budget | lib.rs:247 | auto | med |
| `--population` / `--generations` | int | 128 / 100 (core default lib.rs:305-307; search) | GA size | lib.rs:249-251 | default | low |
| `--move-sidechains` (alias `--rotamers`) | flag | off | lets protein side chains move | lib.rs:260 | NEVER for blocking score | high |
| `--output-format` | pdb/glycam | pdb | | lib.rs:253 | pdb | high |
| `--threads` | int | all? (not stated) | | lib.rs:~257 | all cores | low |
| `--api-base` | url | https://glycoshape.org | API | lib.rs:278 | irrelevant when offline | high |
| `--cache` | path | .reglyco-cache | glycan cache | lib.rs:280 | <DATA_ROOT>/... | high |
| `--offline` | flag | off | never touch network | lib.rs:282 | ON | high |
| `--level` | str | 1 | data level | lib.rs:290 | 1 | high |
| `--anomer` | str | beta | | lib.rs:284 | beta | med |
| `--uniprot`, `--pdb-id`, `--assembly` | str | none | fetch protein remotely | lib.rs:~193-202 | DO NOT USE (sends accession) | high |
| `--protein-offline`, `--protein-cache` | flag, path | off, .reglyco-cache/proteins | | lib.rs:204-206 | set offline | med |
| `--allow-clashes` / `--require-clash-free` | flag | off | build keeps/rejects clashing result | lib.rs:~165-173 | `--allow-clashes` in build so we get a pose and `clash_status` even when blocked | med |
| `--report` | flag | off | report.pdf/json | lib.rs:~256 | off | low |
| `--energy`, `--interact`, `--min` | flags | off | optional energy ranking | EnergyArgs | off | low |
| clash distance | f64 | 1.7 (core default, crates/reglyco-core/src/lib.rs:974) | not a CLI flag in what I read | | | high |
Flags with `~` are approximate lines; re-grep before quoting. The `Scan` subcommand default glycan G14843DJ, 32 x 25 (lib.rs:360-370).

## 2. Ensemble vs single pose; clash measure
- `build`: single GA-optimised pose per site (cluster 0 first, then other clusters, then "wiggle"; paper: "up to 40 times"). Output `search.json` has `clash_status` (`clash_free` or not) and `clash_partners` (lib.rs:4182-4186, `clash_partner_labels` lib.rs:7401 lists which atoms/residues clash).
- `ensemble`: samples frames from the native cluster/phi/psi distribution and "rejects only incompatible frames"; returned frames are all clash-free by construction. `EnsembleSamplingDiagnostics` (lib.rs:4394) contains requested_frames, returned_frames, attempts, acceptance_rate, native_frames, fallback_frames, fallback_used, native_proposals/accepts, mh_proposals/accepts. If native sampling cannot fill the count, a GA-seeded Metropolis-Hastings fallback fills it, so acceptance_rate mixes two samplers (caveat).
- Measure: for each glycan heavy atom (except the reducing-end atom bonded to Asn) vs every protein atom within 1.7 Å: `score += 200*exp(-d^2)` (prepared.rs:~670), start 1.0, break above 2.0; clash-free gate score <= 1.1 (lib.rs:1545/2254/3237). Because one pair at d=1.7 gives 200*exp(-2.89)=11.1 > 0.1, any pair inside the cutoff fails the gate, so the effective hard cutoff equals `clash_distance` = 1.7 Å, matching the paper (my earlier suspicion of a ~2.3-2.8 Å cutoff was wrong: pairs beyond clash_distance are not summed at all). Human: confirm by one synthetic test.
- Protein hydrogens absent; glycan-glycan clashes between sites also scored (pair_score); only 1 site for us.
- Binder as clash partner: yes if it is in the input PDB (see section 1, unproven in code).
- Returned only: pass/fail per frame. No continuous per-frame min-distance is written (not found); get it yourself from output frames with a short script (numpy/gemmi, own code).

## 3. Paper level (Ives 2024)
- Re-Glyco loss: sum over D_ij < 1.7 Å of 200*exp(D_ij^2) [paper form; code uses exp(-d^2), a sign/typo difference in the paper text, human to note]. GA: "128 torsion sets (φ, ψ) across eight generations".
- Validation: GlcNAc Scanning, "93%" agreement with experimental occupancy on 4,259 sequons (739 PDB proteins); AlphaFold test 3,415 proteins, 12,789 sites: "10,821 cases (85%)" clash-free and "1,968 cases (15%)" not, with the A2 heptasaccharide. Re-Glyco Ensemble: "200 frames".
- Limits stated or evident: "does not provide an automatic rotamer search" (2024 version; the 2026 code adds `--rotamers`); protein is rigid; glycan conformers come from MD of free glycan (or with the first GlcNAc), not in the presence of our binder; no glycan-protein interaction energy in the 2024 clash score; occupancy validation is about sequon accessibility, NOT binder blocking. Not validated for antibody/binder shielding in the paper.
- Samples unchanged by the binder: the ensemble weights (cluster populations) are for the free glycan.

## 4. Suggested scoring design [SUGGESTION]
For each of 46 complexes (relaxed PDB, target + binder), two runs with identical seeds, `ensemble --frames 200 --offline`, fixed protein:
1. WITH binder: acceptance_rate_A (or accepts/attempts from diagnostics).
2. WITHOUT binder (target chain only): acceptance_rate_B.
3. Blocking score = 1 - A/B in [0,1] (1 = binder removes almost all glycan conformers). This isolates the binder effect from the target's own crowding. Flag as unreliable when `fallback_used` is true.
4. Complementary: in `build --allow-clashes`, record `clash_status` and `clash_partners` (does a clash partner sit on the binder chain?). Plus from returned frames compute min glycan-heavy-atom to binder distance, and glycan-binder buried-surface overlap (own script). Report the mean of min distance weighted by cluster population.
5. Keep as a rank/score column next to other filters; no threshold. Calibrate on 2-3 complexes by looking at the pictures first.

## 5. Pitfalls and what NOT to do
- Do NOT use `--rotamers`/`--move-sidechains` for the score (moves the protein, hides blockage; also may move binder side chains).
- Do NOT use `--uniprot`/`--pdb-id` (sends accessions to external services) and do NOT run without `--offline` on company runs.
- Fetching glycans by ID from glycoshape.org discloses which glycoform we test (company MS data is server-only). Pre-fetch a generic panel (e.g. several high-mannose and complex types) so the request pattern does not reveal the true glycoform, or fetch from the Mac.
- Do NOT use Level 2 data (no ML-model terms; login).
- Do NOT treat a Pass of the notebook as proof of no steric effect: the glycan is grafted onto a rigid, relaxed complex; a flexible glycan can still shield by crowding at larger distance (>1.7 Å).
- Do NOT use cluster weights as occupancy.
- Do NOT assume binder chain handling; test on one complex with a deliberately overlapping binder.
- The glycan ensemble is the free-glycan MD; first GlcNAc is part of the glycan bundle; Asn624 side-chain rotamer in the relaxed PDB biases results.
- Binary glibc mismatch (server 2.31 vs build 2.35).
- Notebook API_BASE still points to retired glycoshape.io; README says use glycoshape.org.

## 6. Open questions for the human check
1. Does the server's glibc run the prebuilt binary; can it reach glycoshape.org and crates.io (or must the Mac fetch)?
2. DB size and a bulk-download route for Level 1 (not found).
3. Which G-IDs for high-mannose / complex / hybrid; which glycoform for N624 (from the private MS data, do not put in this repo).
4. Does the ensemble report expose attempts/acceptance_rate in report.json (field names read from the struct only, not from real output)?
5. Does the clash test include the binder chain (single test)?
6. Legal view on AGPL + Level 1 CC BY inside the company.
7. Is the 200*exp(D^2) in the paper a typo for exp(-D^2)? (code uses minus).

## READ
Paper full text (PMC11541215, no supplement); ReGlyco repo: README, CHANGELOG, COMMERCIAL-LICENSE, Cargo.toml, docs/release.md, crates/reglyco-cli/src/lib.rs (CLI structs), reglyco-ensemble lib.rs/prepared.rs (loader, API, cache, scoring, diagnostics struct), reglyco-core defaults; GlycoShape-Resources README and the binder-design notebook; glycoshape.org JS bundle for licence strings; GlycoShape repo README/LICENSE.

## NOT read
Paper supplement and extended-data tables; docs other than release.md; the notebook's GPU kernel; GlycoShape DB_scripts and GlycanAnalysisPipeline in detail; legal licence pages themselves; any real output (report.json/search.json) since nothing was run; the Level 2 terms text; GlycoShape performance benchmarks beyond the paper; competing tools (GlycoSHIELD, doGlycans) not compared.
