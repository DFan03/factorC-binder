# Stage-2 Scout: RFD4 Glycan Conditioning & Phase-0 Live SOTA Glycan-Binder Sweep

**STATUS: SUGGESTION** — Public-only codebase, documentation, and Phase-0 Dual-Breadth SOTA audit (2026-11-24 UTC). Nothing was installed or executed; no company target data was queried externally. Human decision required on tool selection (RFD4-Proteina annotated-CIF pilot vs. `RosettaCommons/foundry` RFD3) and weight/code licences before any installation or GPU run.

> **Decision Summary [SUGGESTION]:** Local `RFD4-Proteina` (`v0.0.3`, `bc004fe`) supports glycan atoms as static context via `input_as_annotated_cif=true`, **but its flow model has no dedicated glycan training mix and zero published glycoprotein-binder validation**. In contrast, **`RosettaCommons/foundry` (`RFD3`)** ships a dedicated glycan-bearing binder tutorial (PDB `8S6Z` with `NAG`, atom-level hotspots, and H-bond conditioning) under BSD-3-Clause code. For Stage 2, pair **RFD4-Proteina (annotated CIF) vs. RFD3** in a small dry-run comparison, sequence with **`LigandMPNN`** (`ligand_mpnn`, MIT), co-fold with **`Boltz-2`** (MIT) / **`Chai-1`** (Apache-2.0) / **`OpenFold3`** (Apache-2.0; **`AF3`** is NC-only), and score carbohydrate interfaces with **`BojarLab/glycontact`** (MIT), **`DunbrackLab/IPSAE2`** (MIT), and **`ReGlyco`** (subject to AGPL-3.0 clearance).

---

## 1. Local Baseline Audit (`docs/tools.md` & `docs/tool_dossiers/`)

| Tool | Local Version / Pinned Commit | Glycan-Relevant Status on `work` | Licence Summary | Source |
|---|---|---|---|---|
| **RFD4-Proteina** | `v0.0.3` (`bc004fe61811225b83ef5a815963dfed47dd3639`), HF rev `a06e2509c7033b010fc43614e9fd840303588502` (`main` `6306a21`, +25 commits) | Installed (`env rfd4`). Glycan binder workflow undocumented & untested; Stage 1 used bare target only. | BSD-3-Clause (code & HF card); optional AF3 oracle weights are gated/NC. | [tools.md](../tools.md#L13), [rfd4_proteina.md](rfd4_proteina.md#L15-L20) |
| **ReGlyco / GlycoShape** | `v0.2.3` (`reglyco-0.2.3-linux-x86_64`, `glysys` `fcfe86df`) | Installed binary (`<DATA_ROOT>/pd/tools/reglyco/bin/reglyco`), runs on `glibc 2.31`, offline `--cache` working. | Code: **AGPL-3.0-only** (+ commercial licence); GlycoShape Level 1: **CC BY 4.0**; Level 2: **CC BY-NC-ND 4.0** (forbidden). | [tools.md](../tools.md#L16), [reglyco_glycoshape.md](reglyco_glycoshape.md#L19-L28) |
| **LigandMPNN** | `26ec57ac976ade5379920dbd43c7f97a91cf82de` | Installed (`env mpnn`). Smoke-tested `1HEW` with 3 `NAG` atoms as ligand context; covalent Asn-glycan untested. | MIT (code & weights). | [tools.md](../tools.md#L12), [ligandmpnn_options_used.md](ligandmpnn_options_used.md) |
| **Boltz-2** | `v2.2.1` (`cb04aeccdd480fd4db707f0bbafde538397fa2ac`) | Installed (`env boltz2`). `constraints: bond` supported for CCD ligands & canonical residues. | MIT (code & weights). | [tools.md](../tools.md#L10) |
| **Chai-1** | `v0.6.1` (`8d5ac0f93e9b6ea4c3a6545c253a6381c0f3694b`) | Installed (`env chai1`). Single-sequence mode; covalent glycan CSV restraints supported upstream. | Apache-2.0 (code & weights). | [tools.md](../tools.md#L9) |
| **BoltzGen** | Installed (MIT) | Unused after Stage 1 bare-target proxy test (3/100 vs RFD4 29/100). | MIT. | [generator_choice_RFD4_vs_BoltzGen.md](../generator_choice_RFD4_vs_BoltzGen.md) |
| **AlphaFold 3** | `v3.0.1` (`/opt/soft/alphafold3`) | Installed (`env af3`, 627 GB DBs); not yet run by this project. | **Non-commercial weights** (`WEIGHTS_TERMS_OF_USE.md`); requires legal clearance. | [tools.md](../tools.md#L2) |
| **Rosetta 3.13** | `2021.16.61629` (`/opt/soft/rosetta`) | Includes `glycan_clash_check` and `dock_glycans` MPI binaries; not executed. | **Academic / non-profit only** (skip for company production). | [tools.md](../tools.md#L3) |

---

## 2. RFD4-Proteina Glycan Conditioning Syntax & Repo-vs-Paper Gaps

### 2.1 Public Conditioning Syntax (`RosettaCommons/RFD4-Proteina`)
* **Input Path (`input_as_annotated_cif`):** RFD4-Proteina accepts annotated `.cif`/`.cif.gz`/`.bcif` files (via AtomWorks / `skills/rfd4-proteina-annotated-cif/SKILL.md` or `docs/how-to/input_prep/python-api.md`) or YAML/JSON `condition_spec` files.
  * **Trap:** `input_as_annotated_cif: false` ignores pre-existing annotations, adds heavy atoms, converts `MSE -> MET`, and its effect on glycans is **undocumented** ([rfd4_proteina.md](rfd4_proteina.md#L114)). For glycosylated targets, prepare an annotated CIF preserving covalent bonds, charges, and glycan atoms (`AGENTS.md`: *"Preserve bonds, annotations, charges, and intended conditioning; do not silently repair incomplete residues or atomize inputs"*), and pass `input_as_annotated_cif: true`.
* **Atom & Residue Selection (`sel('chain/res_name/res_id/atom_name')`):**
  * `res_id` in `contig` and `conditions` is mmCIF **`label_seq_id`** (not `auth_seq_id`), and overlapping condition blocks are last-write-wins ([rfd4_proteina.md](rfd4_proteina.md#L115)).
  * **`C_CRDGRP`:** Internal-coordinate backbone group (`sel('A/*/*/[N,CA,C,O]') and not has_nan_coord()`). Do **not** combine `C_CRD` and `C_CRDGRP` on the same atoms.
  * **`C_CRD`:** Absolute 3D coordinate conditioning — required if fixing non-polymer / atomized sugar coordinates (`NAG`, `BMA`, `MAN`, `FUC`) or ligand poses.
  * **`C_SEQ`:** Sequence identity conditioning on fixed chains/residues.
  * **`C_HOT`:** Atom-level or residue-level hotspot mask (e.g., `sel('A/*/56/[CG,OH]')` or specific sugar ring hydroxyls/acetamido atoms); `hotspot_obedience` uses `max_hotspot_distance: 4.5` A in YAML (`design_metrics.yaml:19`) vs `7.0` A in Python (`hotspots.py:22`).
* **AF3 Oracle Modifier Encoding:** Inside RFD4's optional evaluation code (`af3_oracle.py:276`, `run_alphafold_batch.py:151`), protein-linked modifiers use custom CCD codes `L:{index}` with `fix_standalone_glycans=True`.

### 2.2 Known Repo-vs-Paper Gaps & Caveats for Glycan-Binder Design
1. **Flow-Model Glycan Training Deficit (Critical):** Paper Table S1 (`p.31`) shows `"PDB glycans"` (4%) and `"Reglycosylated structures (Re-Glyco)"` (6%) are in the **Autoencoder training mix only** — the flow-model pretraining and LoRA fine-tuning mixes have **zero** dedicated glycan/Re-Glyco datasets (`"-"`). Flow training encounters glycans only incidentally via PDB interfaces / PLINDER and via AE latents (sugar anchor = anomeric carbon, S3.2.1 `p.46`; bond-graph Asn-GlcNAc linkage features, S2.3.3 `p.38-39`).
2. **No Glycoprotein-Binder Validation:** The paper's glycan wet-lab experiment (`Fig. 5a-c`, `p.15-16`) scaffolds a *glycan-bearing* protein to retain Man9/Glc1Man9 by shielding core GlcNAc — it does **not** test *de novo* binders recognizing a glycosylated epitope ([rfd4_proteina.md](rfd4_proteina.md#L138)).
3. **Vocabulary Ambiguity:** The sequence head has 147 classes (`13 glycan classes`, `NAG` dominant), while `developer-guide.md:188-190` notes the 100-PTM/20-glycan panel is a **test panel**, not the model's full configured vocabulary.
4. **`OffTargetSubstitutionTransform` Limitation:** `docs/how-to/advanced/pre-oracle-transforms.md:21-25` explicitly does **not** handle covalent bonds to glycans (cannot natively run bare-vs-glycosylated specificity substitution inside `rfd4-evaluate`).
5. **`ppi.pass` Bug (#59, PR #60 open) & Geometry Issues (#92–94, open):** `ppi.pass` silently evaluates to `0` under `C_CRDGRP` (compute pass/fail externally); `C_CRDGRP` can also introduce stretched peptide bonds (up to 9.5 A reported in #94) — check raw peptide `C-N` and glycosidic `ND2-C1` / `O4-C1` bond distances before downstream MPNN/refold.

---

## 3. Phase-0 Dual-Breadth Live SOTA Sweep (2025–2026)

Checked against `work` constraints: **Ubuntu 20.04 (`glibc 2.31`), 1x A100-SXM4-80GB (`CUDA <= 12.8`), no `sudo`, no Docker/Apptainer, offline-friendly (`hf-mirror.com` / local cache), and commercial-clean licensing.**

### 3.1 Tier-1 Organizations (Generators, Inverse Folding & Co-Folders)

| Tool / Org | Role | Glycan / Covalent PTM Support & Known Caveats | `work` Compatibility (glibc 2.31 / A100 / Offline) | Licence (Code & Weights) |
|---|---|---|---|---|
| **RFdiffusion3 (`RosettaCommons/foundry`)** | All-atom binder generator | **Best-documented glycan binder workflow:** `models/rfd3/docs/tutorials/binder_design_tutorial.md` includes explicit PDB `8S6Z` (`NAG` PTM) binder example; supports atom-level `select_hotspots`, `infer_ori_strategy: "hotspots"`, and `select_hbond_donor` / `select_hbond_acceptor` (H-bond conditioning requires `HBPLUS` binary). | **Good:** Python 3.12 (`pip install "rc-foundry[rfd3]"` — avoid `uv` overwriting CUDA PyTorch); weights downloaded via `foundry install rfd3 --checkpoint-dir ...` then offline; A100 80GB fine. | Code: **BSD-3-Clause**. Weights: openly downloadable without login wall, **but no standalone weights licence file** (UW CoMotion check recommended for commercial certainty). |
| **RF3 (`RosettaCommons/foundry`)** | All-atom structure predictor | Preserves inter-residue non-backbone crosslinks (disulfides, glycans, covalent ligands) via `atomworks` CCD metadata (`rf3_foundry_01_24_latest_remapped.ckpt`). | **Good:** Same `rc-foundry[all]` Python 3.12 env + offline weights. | Same as Foundry above (BSD-3-Clause code; check weights terms). |
| **RFD4-Proteina (`RosettaCommons/RFD4-Proteina`)** | All-atom latent flow generator | Annotated CIF + `C_CRD` / `C_HOT` (`input_as_annotated_cif=true`) preserves glycans as static context, but **untested for glycan binders** and flow model lacks glycan training mix. | **Installed** (`v0.0.3`, native backend only; BioIR requires CUDA 13). | **BSD-3-Clause** (code & HF weights). |
| **RFdiffusionAA (`baker-laboratory/rf_diffusion_all_atom`)** | Legacy all-atom generator | Supports small molecules / non-protein atoms, but largely superseded by RFD3 for glycan/PTM binder conditioning. | **Fair:** Older env stack; Docker often assumed. | **BSD-3-Clause** (code & weights). |
| **LigandMPNN (`dauparas/LigandMPNN`)** | Atomic-context sequence design | `ligand_mpnn` parses `HETATM` sugars (`NAG`, `BMA`, `MAN`, `FUC`) via ProDy (`--ligand_mpnn_cutoff_for_score`). **Caveat:** Static coordinates only; does not sample glycan torsions; enforce `--omit_AA CP` / `--bias_AA "C:-100,P:-100"`. | **Installed** (`env mpnn`, offline). | **MIT** (code & weights). |
| **Boltz-2 (`jwohlwend/boltz`)** | Co-folding & affinity | `constraints: - bond: atom1: [A, idx, ND2], atom2: [G1, 1, C1]` with `ccd: NAG`. **Caveat:** CCD `NAG` retains leaving `O1` atom unless manually pruned/minimized; multi-sugar chains can show bond-length strain. | **Installed** (`v2.2.1`, offline `msa: empty`). | **MIT** (code & weights). |
| **Chai-1 (`chaidiscovery/chai-lab`)** | Co-folding | `>glycan\|...` (`NAG`) in FASTA + CSV `covalent` restraint (`chainA,res_idxA,chainB,res_idxB,covalent,1.0,0.0,0.0`); verify exact atom name (`@ND2` vs `@N`) on Asn. | **Installed** (`v0.6.1`, offline ESM2 single-seq). | **Apache-2.0** (code & weights). |
| **BoltzGen (`HannesStark/boltzgen`)** | Universal binder generator | `v0.3.1+` adds `constraints -> bond`, but repo notes branched glycans treated as small-molecule entities can yield unrealistic conformations. | **Installed** (needed `--use_kernels false` on `work`). | **MIT**. |
| **AlphaFold 3 (`google-deepmind/alphafold3`)** | Co-folding gold standard | Native `bondedAtomPairs` + CCD (`NAG`, `BMA`, `MAN`, `FUC`); auto-drops aldose `O1` leaving atom (`Issue #159`; sialic acid `SIA` ketose `O2` not auto-dropped). | **Installed** (`v3.0.1`, `/opt/soft/alphafold3`, offline). | **Non-commercial weights** (`WEIGHTS_TERMS_OF_USE.md`). |
| **OpenFold3 (`aqlaboratory/openfold-3`)** & **Protenix (`bytedance/Protenix`)** | Open AF3-class co-folders | AF3-style `bondedAtomPairs` JSON schema for covalent glycans & multi-CCD ligands. | **Good:** Linux CUDA 12 PyTorch; offline after HF-mirror weight fetch. | **OpenFold3:** **Apache-2.0** (commercial-safe AF3 replacement). **Protenix:** Apache-2.0 code, **check v2 weights restrictions**. |
| **NVIDIA BioNeMo (`NVIDIA-BioNeMo/bionemo-agent-toolkit`)** | Agent skill catalog | Exposes `rfd4-proteina-*`, `boltz2-nim`, `proteinmpnn-nim` skills (parameter guardrails, fold-back rules). **Never** use hosted NIM APIs or Docker on `work`. | Reference patterns only (skills markdown). | Apache-2.0 / NVIDIA skill repo. |

### 3.2 Specialist Academic Glycobiology & Interface Labs (2025–2026)

| Tool / Lab | Role | Capabilities & Glycan Specificity | `work` Compatibility (glibc 2.31 / Offline) | Licence & Risk Verdict |
|---|---|---|---|---|
| **ReGlyco + GlycoShape** (`Ojas-Singh/ReGlyco`, Fadda Lab, 2026 bioRxiv `10.64898/2026.04.16.718906`) | Glycan ensemble grafting, clash filter & Amber/GLYCAM scorer | Native Rust (`GlySys` ff14SB/GLYCAM06j-1). Adds `--move-sidechains`/`--rotamers`, `--interact` (LJ+Coulomb protein–glycan energy), `--energy`, and `--min` (5 A local minimization). Used in 2026 NiV-G / hEPO binder-filtering benchmarks. | **Installed** (`v0.2.3`, runs on `glibc 2.31` despite `ubuntu-22.04` build; `--offline --cache` verified). | **AGPL-3.0-only** (+ separate commercial licence); GlycoShape Level 1 = **CC BY 4.0** (safe), Level 2 = **CC BY-NC-ND** (forbidden). |
| **GlyContact** (`BojarLab/glycontact`) | 3D protein–glycan interface analyzer | Pure Python toolkit (`glycowork` ecosystem) computing glycan SASA, glycosidic $\phi/\psi/\omega$ torsion angles, and carbohydrate–protein atomic contact maps. | **Excellent:** Pure Python (`pip install glycontact`), offline, zero GPU needed. | **MIT** (commercial-clean). |
| **IPSAE2** (`DunbrackLab/IPSAE2`) | Directional heterocomplex PAE scorer | Extends `ipSAE` from protein–protein to **protein–ligand / heterocomplex** interfaces (`cif` + PAE JSON/NPZ, $d_0=2\text{ \AA}$ for ligands). | **Excellent:** Pure Python CLI/package, offline. | **MIT** (commercial-clean). |
| **Glycosylator** (`tlemmin/glycosylator`) | 3D glycan builder & clash-clearing GA | Pure Python (`BuildAMol`-backed) toolkit to graft/modify 3D glycans on proteins and clear clashes via GA. Useful for building clean glycosylated target inputs. | **Excellent:** Pure Python (`pip install glycosylator`), offline. | **MIT** (commercial-clean). |
| **JAAG** (`chinchc/JAAG`) | AF3 branched-glycan JSON assembler | Converts GlycoCT/drawn glycan trees into valid AF3 `bondedAtomPairs` JSON inputs. | **Good:** Local Python/web utility, offline-runnable. | **Apache-2.0** (commercial-clean). |
| **CLIMBS** (`Parmeggiani-Lab/sugar_binding_predictor2`, Bristol/Woolfson, ACS) | Carbohydrate–protein GNN classifier | Geometric GNN (`SphereNet` + `PNA`) trained on CH-$\pi$ (Trp/Tyr) and H-bond minimal sugar-binding sites; outputs binary binding score. | **Poor:** Legacy stack (`python=3.8`, `torch 1.13+cu117`, `dive-into-graphs`). | **No `LICENSE` file** in repo (= all rights reserved by default; skip unless author grants licence). |
| **DeepGlycanSite** (`xichengeva/DeepGlycanSite`) | Carbohydrate binding-site predictor | Equivariant GNN + Transformer predicting sugar-binding pockets on protein structures. | Fair (PyTorch GNN). | **CC BY-NC 4.0 (Non-Commercial)** — skip for company use. |
| **GlycoSHIELD-MD** (`Dioscuri-Biophysics/GlycoSHIELD-MD`) | Rapid glycan-shield MD grafting | Grafts MD glycan conformer libraries and computes SASA shielding via GROMACS (`gmx 2024.2` is on `work`). | **Fair:** Requires GROMACS pipeline coupling; heavier than `ReGlyco`. | **GPLv3** (code). |
| **Vina-Carb** (GLYCAM-Web) | Carbohydrate docking | AutoDock Vina v1.1.2 modified with `CHI` glycosidic torsion terms. | **Poor:** C++ manual build requiring legacy Boost `1.41.0`. | Apache-2.0 base / academic distribution. |

---

## 4. Stage-2 Recommendations & Open Questions for Human Check [SUGGESTION]

1. **Backbone Generation — A/B Dry Run (`RFD4-Proteina` vs `RFD3`):**
   - **Arm A (Zero new install):** Test `RFD4-Proteina` (`v0.0.3`) with `input_as_annotated_cif=true` on a glycan-bearing target CIF (`C_CRDGRP` on target protein backbone, `C_CRD` on glycan heavy atoms, `C_SEQ` on target, `C_HOT` split across glycan ring/acetamido atoms + adjacent peptide epitope residues). Inspect raw output for glycan-retention, geometry (`C-N` and `ND2-C1`/`O4-C1`), and whether generated binders actually contact the sugar rather than avoiding it.
   - **Arm B (SOTA glycan-conditioned alternative):** Install `RosettaCommons/foundry` (`rc-foundry[rfd3]`) in a separate Python 3.12 env on `<DATA_ROOT>/` (once weights licence is cleared) and run its documented `8S6Z`-style `select_hotspots` + `infer_ori_strategy: "hotspots"` (+ optional `select_hbond_acceptor`/`donor` with `HBPLUS`) on the same target.
2. **Sequence Design:** Run `LigandMPNN` (`--model_type ligand_mpnn`, MIT) with explicit glycan `HETATM` atoms retained in the PDB context and hard Cys/Pro exclusion (`--omit_AA CP` + post-check `0 Cys, 0 Pro`).
3. **Co-Folding & Multi-Oracle Verification:**
   - Replace/supplement `AF3` (NC weights) with **`OpenFold3`** (Apache-2.0, `bondedAtomPairs`) alongside **`Boltz-2`** (MIT, `constraints: bond`, checking `O1` leaving-atom geometry) and **`Chai-1`** (Apache-2.0, `>glycan|` + `covalent` CSV).
4. **Glycan-Interface Scoring Stack (Commercial-Clean Core):**
   - Add **`BojarLab/glycontact`** (MIT) for glycan-binder contact maps, glycan SASA burial, and glycosidic torsion validity, plus **`DunbrackLab/IPSAE2`** (MIT) for directional ligand/heterocomplex PAE scoring.
   - Use **`ReGlyco`** (`--interact` / `ensemble`, checking AGPL-3.0 commercial policy) to verify that the docked/co-folded glycan pose occupies a populated MD conformer cluster without internal steric clash.

### Open Questions for Human Sign-Off
1. **Licence Clearances:** Approve/reject (a) `RosettaCommons/foundry` RFD3/RF3 weights (BSD-3-Clause code, no standalone weights licence file), (b) `ReGlyco` (`AGPL-3.0-only`), and (c) `AF3` (`NC` weights) vs. installing **`OpenFold3`** (`Apache-2.0`) for Stage 2.
2. **Pilot Scope:** Approve installing `rc-foundry[rfd3]` (and optionally `glycontact`, `IPSAE2`, `glycosylator`) under `<DATA_ROOT>/` for a 20-design A/B dry run (`RFD4` annotated CIF vs `RFD3`), vs. testing `RFD4` annotated CIF alone first?
3. **Glycan Scope on `work`:** Which specific glycan tree/monosaccharide representation (from the MS data; no confidentiality restriction as of 2026-11-30) should be constructed privately on `work` for Stage-2 inputs?
4. **`docs/tools.md` Pointer:** If accepted, instruct `Hydrogen` / `Main` to add a one-line pointer to `docs/tool_dossiers/rfd4_glycan_scout.md` in `docs/tools.md`.

---

## READ / NOT READ Provenance
* **READ (local):** `docs/tools.md`, `docs/tool_dossiers/rfd4_proteina.md`, `docs/tool_dossiers/_parts/rfd4_{docs,configs,paper_si,source}.md` (targeted sections), `docs/tool_dossiers/reglyco_glycoshape.md`, `docs/tool_dossiers/ligandmpnn_options_used.md`, `docs/generator_choice_RFD4_vs_BoltzGen.md`, `agents/silicon-scout/AGENT.md`, `agents/silicon-scout/references/community_sources.md`, `.agents/skills/silicon-tool-scout/SKILL.md`.
* **READ (public web summaries via `search_web`, 2026-11-24 UTC):** Public GitHub/bioRxiv/PMC summaries for `RosettaCommons/RFD4-Proteina`, `RosettaCommons/foundry` (`RFD3`, `RF3`, `8S6Z` tutorial, `LICENSE.md`), `google-deepmind/alphafold3` (`bondedAtomPairs`, Issue #159), `jwohlwend/boltz`, `chaidiscovery/chai-lab`, `HannesStark/boltzgen`, `aqlaboratory/openfold-3`, `bytedance/Protenix`, `NVIDIA-BioNeMo/bionemo-agent-toolkit`, `dauparas/LigandMPNN`, `baker-laboratory/rf_diffusion_all_atom`, `Ojas-Singh/ReGlyco` (2026 bioRxiv `10.64898/2026.04.16.718906`), `Parmeggiani-Lab/sugar_binding_predictor2` (CLIMBS), `BojarLab/glycontact`, `DunbrackLab/IPSAE2`, `tlemmin/glycosylator`, `chinchc/JAAG`, `xichengeva/DeepGlycanSite`, `Dioscuri-Biophysics/GlycoSHIELD-MD`, `RosettaCarbohydrate`, `Vina-Carb`.
* **NOT READ (raw line-by-line code):** Network `curl` from the Mac sandbox is disabled, so exact `file:line` CLI parser tables for new candidate tools (`RosettaCommons/foundry` RFD3, `OpenFold3`, `glycontact`, `IPSAE2`) were **not** cloned/audited at `file:line` level yet. **Per `CLAUDE.md` Rule 6, compile a full Mode-2 `file:line` tool dossier (pinned 40-char SHA) before configuring or running any newly chosen tool.**
