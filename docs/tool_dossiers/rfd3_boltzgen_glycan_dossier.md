# Rule-6 Code-Level Dossier: `RFD3` (`RosettaCommons/foundry`) & `BoltzGen` for Covalent N-Glycan Binder Generation

**STATUS: SUGGESTION** — Public code, documentation, and issue audit (2026-11-24 UTC). Zero company targets, accessions, or MS glycoforms were queried externally; zero SSH to `work` was executed. Human decision required before installing `rc-foundry[rfd3]` or launching any Stage-2 dry run.

> **Decision Line [SUGGESTION]:** For covalent N-glycan glycoprotein binder generation, **`RFD3` (`RosettaCommons/foundry`)** is the strongest generative candidate technically—it ships an explicit `NAG` glycan-binder tutorial (`8S6Z`), atom-level `select_hotspots`, `select_hbond_acceptor` / `select_hbond_donor`, and `select_buried` (RASA) conditioning—pending human/legal clearance of its weights (BSD-3-Clause code, no standalone weights licence file) and `HBPLUS` binary availability. **`BoltzGen v0.3.2`** (already installed, **MIT code + weights**) supports `constraints: bond:` + `leaving_atoms:` in YAML, **but** lacks atom-level hotspots and H-bond conditioning, and Issue #158 warns of distorted glycan conformations. Run a controlled A/B dry run (**`RFD3` vs annotated-CIF `RFD4-Proteina`**, optionally keeping `BoltzGen` as an MIT-clean baseline if `file:` `.cif` `_struct_conn` glycans validate cleanly under `boltzgen check`).

---

## 1. `RosettaCommons/foundry` (`RFD3` — RFdiffusion3)

### 1.1 Provenance & Environment
* **Repository:** `https://github.com/RosettaCommons/foundry` (branch: `production`; PyPI: `rc-foundry==0.2.0`).
* **Pinned 40-char Commit SHA:** `UNVERIFIED` in this Mac sandbox (`curl`/`git ls-remote` network is disabled in sandbox). **Mandatory pre-install step:** pin exact `HEAD` commit SHA via `git ls-remote https://github.com/RosettaCommons/foundry production` before cloning or installing.
* **Key Source & Doc Paths Inspected (public GitHub):**
  * `models/rfd3/docs/tutorials/binder_design_tutorial.md` (glycan-bearing target tutorial: PDB `8S6Z`)
  * `models/rfd3/docs/input.md` (input JSON/YAML schema, `InputSelection` mini-language, `dialect: 2`)
  * `models/rfd3/src/rfd3/transforms/pipelines.py` (`AnnotateCovalentModifications`) & `DesignInputSpecification` Pydantic model (`models/rfd3/src/rfd3/`)
  * `atomworks.io.parser.parse` (`RosettaCommons/atomworks` CIF/PDB parser & `_struct_conn` handler)
  * `LICENSE.md` (BSD-3-Clause)
  * *(Note: exact internal line numbers inside `foundry` `.py`/`.md` files could not be counted via raw `cat -n` because sandbox network is disabled; verify `file:line` in the pinned clone on `work` before production runs.)*

### 1.2 Covalent N-Glycan & Branched Oligosaccharide Input Schema
1. **Input Format (`.cif` strongly preferred over `.pdb`):**
   * `DesignInputSpecification` triggers strict validation errors on `.pdb` files with non-standard residues / `HETATM` records; **use mmCIF (`.cif`)** with explicit `_struct_conn` (`covale`) entries linking `ASN` `ND2` -> reducing-end `NAG` `C1` and intra-glycan glycosidic links (`O4`/`O6`/`O3` -> `C1` across `NAG`, `BMA`, `MAN`, `FUC`, `GAL` units).
   * **AtomWorks Parser Pitfall:** Non-polymers must be parsed through standard `atomworks.io.parser.parse`; bypassing it can raise `Duplicate atom names detected in the same residue -- cannot infer struct_conn`. Also ensure `AnnotateCovalentModifications` transform kwargs match the pinned `atomworks` version (`models/rfd3/src/rfd3/transforms/pipelines.py`).
2. **The Shipped `8S6Z` (`NAG`) Glycan-Binder Tutorial (`models/rfd3/docs/tutorials/binder_design_tutorial.md`):**
   * Target is CD28 (PDB `8S6Z`, chains `C`/`F`) carrying explicitly modeled `NAG` glycans.
   * **PyMOL Preparation Warning:** Standard protein-only cleaning (`remove not (bb. or sc.)`) **strips glycans**. The tutorial instead selectively removes solvent and non-glycan additives (`remove solvent`, `remove resn ZN`, `remove resn GOL`, `remove resn IMD`, unwanted Fab chains `A, B, D, E, F`), keeping CD28 and its attached `NAG` residues organized cleanly in the input structure.

### 1.3 Conditioning & Contig Options (`DesignInputSpecification`, `dialect: 2`)

| Key | Type / Syntax | Meaning & Glycan Conditioning Role | Source | Suggested Stage-2 Setting `[SUGGESTION]` |
|---|---|---|---|---|
| `dialect` | `int` (`2` default; `1` legacy) | Input schema version for `InputSelection` | `models/rfd3/docs/input.md` | `2` |
| `input` | `path` | Target structure (`.cif` with `_struct_conn` for N-glycans) | `models/rfd3/docs/input.md` | Glycosylated target `.cif` |
| `contig` | `str` | Binder length range + `/0` break + preserved target & glycan chains (e.g., `"55-88,/0,A1-150"`) | `binder_design_tutorial.md` | `"60-100,/0,<target_and_glycan_chains>"` |
| `infer_ori_strategy` | `"com"` \| `"hotspots"` | Places diffusion origin (`ori_token`) at structure COM or `10 A` outward from hotspot COM | `models/rfd3/docs/input.md` | `"hotspots"` |
| `select_hotspots` | `dict` (`InputSelection`) | Atom- or residue-level target contacts (`<= 4.5 A` heavy atom). Supports `"ALL"`, `"TIP"`, or explicit atom CSVs (e.g., `{"B37": "CB,CD1,CG1"}` or sugar ring atoms) | `models/rfd3/docs/input.md` | Split between glycan ring/acetamido atoms & nearby peptide epitope |
| `select_hbond_acceptor` | `dict` (`InputSelection`) | Conditions binder donors to H-bond specified target acceptor atoms (e.g., `{"G1": "O3,O4,O6,O7"}`) | `models/rfd3/docs/input.md` | Target key sugar hydroxyl/carbonyl oxygens *(requires `HBPLUS`)* |
| `select_hbond_donor` | `dict` (`InputSelection`) | Conditions binder acceptors to H-bond specified target donor atoms (e.g., `{"G1": "N2,O3,O4,O6"}`) | `models/rfd3/docs/input.md` | Target sugar `N2`/hydroxyl donors *(requires `HBPLUS`)* |
| `select_buried` / `select_partially_buried` / `select_exposed` | `dict` (`InputSelection`) | RASA burial conditioning for target/ligand atoms | `models/rfd3/docs/input.md` | Optional `select_partially_buried` / `select_buried` on glycan core |
| `is_non_loopy` | `bool` | Suppresses excessive loop content in generated binder | `binder_design_tutorial.md` | `true` (test in dry run) |

### 1.4 Licence, Weights & `work` Server Compatibility
* **Code Licence (`LICENSE.md`):** **BSD-3-Clause** (commercial use, modification, redistribution permitted).
* **Weights Licence (`rfd3_latest.ckpt`):** Downloaded openly via `foundry install rfd3 --checkpoint-dir <dir>` or `https://files.ipd.uw.edu/pub/rfd3/...` without a login wall or explicit NC click-through. **CRITICAL CAVEAT:** `LICENSE.md` explicitly covers "the software"; there is **no standalone weights licence file** in the repository. Commercial certainty requires human/legal sign-off (or UW CoMotion confirmation).
* **Ubuntu 20.04 (`glibc 2.31`) / A100-80GB (`CUDA <= 12.8`) / Offline Installability:**
  * Install in a clean Python `3.12` conda env with pre-installed CUDA-12 PyTorch and `pip >= 26.2.2` using `pip install "rc-foundry[rfd3]"` (**do NOT use `uv`**, which can overwrite CUDA PyTorch wheels).
  * **Network caveat:** `files.ipd.uw.edu` is NOT HuggingFace (`HF_ENDPOINT=https://hf-mirror.com` does not mirror it). Pre-fetch weights on Mac if `work` cannot reach `files.ipd.uw.edu` quickly, then `rsync` to `<DATA_ROOT>/pd/weights/rfd3/` (`FOUNDRY_CHECKPOINT_DIRS`).
  * **External Dependency (`HBPLUS`):** H-bond conditioning/metrics (`select_hbond_acceptor` / `select_hbond_donor`) require the `HBPLUS` binary (`HBPLUS_PATH` in `.env`); without `HBPLUS`, H-bond metric evaluation errors (`Could not calculate hbond metrics: could not convert string to float: ''`). Check `HBPLUS` licence and `glibc 2.31` compatibility before enabling H-bond conditioning.

---

## 2. `BoltzGen` (`HannesStark/boltzgen`, Installed `v0.3.2` on `work`)

### 2.1 Provenance & Local Installation Status
* **Repository:** `https://github.com/HannesStark/boltzgen`
* **Installed Tag & Pinned 40-char Commit SHA:** **`v0.3.2`** = **`31d9d9b9c72245b4ed6fe8742d6fbf4e1a3552a0`** (PR #218 fix included: `binding` no longer dropped when combined with `not_binding` in `src/boltzgen/data/parse/schema.py` lines `2204–2219`).
* **Local `work` Setup ([install_boltzgen.sh](file://<HOME>/Desktop/protein-design/scripts/server/install_boltzgen.sh), [run_boltzgen_arm.sh](file://<HOME>/Desktop/protein-design/scripts/design/run_boltzgen_arm.sh)):**
  * Conda env `boltzgen` (Python 3.12, `torch==2.7.1+cu126`, `numpy==2.0.2`), weights cached in `<DATA_ROOT>/pd/weights/boltzgen` (`--cache`).
  * **CUDA 12 Pinning Trap:** `install_boltzgen.sh:2` notes newer `boltzgen` releases pull CUDA 13 dependencies (`work` driver is `<= 12.8`). **Stay pinned to `0.3.2`** unless driver/torch compatibility is verified.
  * **Runtime Workaround:** Installed `boltzgen` required `--use_kernels false` due to `cuequivariance` import mismatch with `torch 2.7.1`, has **no `--seed` CLI flag**, and requires `--inverse_fold_avoid CP` to obey the 0 Cys / 0 Pro rule ([generator_choice_RFD4_vs_BoltzGen.md](../generator_choice_RFD4_vs_BoltzGen.md)).

### 2.2 YAML Schema for Covalent Ligands & Branched N-Glycans (`src/boltzgen/data/parse/schema.py`)

| YAML Key | Syntax & Indexing Rules | Glycan Behavior & Caveats | Source |
|---|---|---|---|
| `entities -> protein` | `id: B`, `sequence: 60..100` | Designs binder chain; variable lengths affect `bond` index rules below | `README.md`, `configs/design/boltzgen_N624.yaml` |
| `entities -> file` | `path: target.cif`, `include: - chain: id: A`, `res_index: ...` | Loads pre-built protein/glycan `.cif`. Residue indices use canonical mmCIF **`label_seq_id`** (not `auth_seq_id`) | `src/boltzgen/data/parse/schema.py` |
| `entities -> ligand` | `id: G1`, `ccd: NAG` *(or `smiles: ...`)* | `ccd:` uses PDB Chemical Component Dictionary atom names (`C1`, `O4`, `O6`, `O1`). Never use `smiles:` for glycans (Issue #158) | `README.md`, `schema.py`, Issue #158 |
| `binding_types` | `binding: 5..20` / `not_binding: "all"` (or `B`/`N`/`u` string) | **Soft residue/chain-level** site preference (`PR #218` fixed simultaneous `binding` + `not_binding` in `v0.3.2`). **No atom-level hotspot syntax** | `schema.py:2204-2219` (`v0.3.2`) |
| `constraints -> bond` | `atom1: [Chain, ResIdx, Atom]`, `atom2: [Chain, ResIdx, Atom]` | Creates a **hard covalent bond** (added in `v0.3.0`). Uses `label_seq_id` for file chains and **minimum sampled length** for variable-length designed chains. **Cannot express non-covalent H-bonds or distance restraints** | `schema.py`, `README.md` |
| `leaving_atoms` | `- atom: [Chain, ResIdx, Atom]` | Explicitly deletes condensation leaving atoms (e.g., `O1` on reducing-end sugar `C1` linkages) to maintain valid valency; stripped before structural featurization | `src/boltzgen/data/parse/schema.py` |

### 2.3 Specific Limitations for Multi-Sugar Branched N-Glycans (7-, 9-, 12-Sugar Trees)
1. **Issue #158 (*"Can BoltzGen be used to target glycans?"*):** Explicitly reports distorted / unrealistic carbohydrate conformations when glycans are fed as generic small molecules (`smiles`).
2. **High Manual Error Surface for Branched Trees (7 / 9 / 12 Sugars):** If built in YAML from individual `ccd:` ligands (`NAG`, `BMA`, `MAN`, `FUC`, `GAL`), a 7-, 9-, or 12-sugar branched N-glycan requires **7–12 separate `ligand` blocks, 7–12 `constraints: bond:` entries, and 7–12 `leaving_atoms:` (`O1`) entries**, each matched to exact linkage atoms (`ND2-C1`, `O4-C1`, `O6-C1`, `O3-C1`, `O2-C1`). Attempting to pass the glycosylated target as a pre-built `.cif` under `entities -> file:` is cleaner, **but** whether `boltzgen 0.3.2` preserves multi-branch `_struct_conn` glycan trees without dropping linkages or distorting pyranose chairs during its Boltz-2 folding step is **untested** (run `boltzgen check` + 1-design inspection first).
3. **No Atom-Level Hotspots or H-Bond Conditioning:** Unlike RFD3, BoltzGen cannot target specific sugar hydroxyls (`O3`/`O4`/`O6`) or acetamido carbonyls (`O7`), nor enforce binder-glycan H-bonds—only soft residue/chain `binding_types`.
4. **Protocol Choice:** `--protocol protein-anything` supports mixed protein+ligand targets; `--use_kernels false` is required on `work` (`torch 2.7.1`), and Stage-1 bare-target testing gave lower raw structural pass rates than RFD4 (`3/100` vs `29/100`, though BoltzGen's full 6-step run timed out at 5 min).

### 2.4 Licence (Code & Weights)
* **Code (`HannesStark/boltzgen`) & Weights (`boltzgen/boltzgen-1` on HuggingFace):** Both **MIT License** — explicitly permissive for unrestricted commercial and academic use.

---

## 3. Side-by-Side Comparison: `RFD3` vs `BoltzGen v0.3.2` vs `RFD4-Proteina v0.0.3`

| Dimension | **`RFD3` (`RosettaCommons/foundry`)** | **`BoltzGen` (`v0.3.2`, `31d9d9b`)** | **`RFD4-Proteina` (`v0.0.3`, `bc004fe`)** |
|---|---|---|---|
| **Status on `work`** | Not yet installed | **Installed** (`env boltzgen`, weights cached) | **Installed** (`env rfd4`, weights cached) |
| **Covalent N-Glycan Target Input** | `.cif` with `_struct_conn` (`covale`) via `atomworks.io.parser.parse`; explicit **`8S6Z` (`NAG`)** tutorial | `.cif` (`file:` using `label_seq_id`) OR explicit `ccd:` + `constraints: bond:` + `leaving_atoms:` (`O1`) | Annotated `.cif` (`input_as_annotated_cif=true`) preserving bonds/charges (`C_CRD` on glycan + `C_CRDGRP` on protein) |
| **Branched Multi-Sugar Handling (7/9/12-mer)** | Native all-atom CIF context via AtomWorks; untested at 12-mer scale here, must verify `_struct_conn` | Distorted via SMILES (Issue #158); `ccd:` requires 7–12 manual `bond` + `leaving_atoms`; `.cif` preservation untested | Untested; flow-model mixes have **0% glycan/Re-Glyco training data** (AE-only, Table S1) |
| **Atom-Level Hotspots** | **Yes:** `select_hotspots` (`{"ChainRes": "C1,O4,O6"}` / `"TIP"` / `"ALL"`) + `infer_ori_strategy: "hotspots"` | **No:** residue/chain-level `binding_types` only (soft constraint) | **Yes:** `C_HOT` (`sel('chain/res/id/[atom1,atom2]')`) |
| **H-Bond & Burial Conditioning** | **Yes:** `select_hbond_acceptor`, `select_hbond_donor` (needs `HBPLUS`), `select_buried` (RASA) | **No** (hard covalent `bond` only; no non-covalent H-bond constraint) | Limited (`C_HB`, `C_RAS` exist in `annotations.md` but undocumented for glycan binders) |
| **0 Cys / 0 Pro Enforcement** | Downstream `LigandMPNN` (`--omit_AA CP`) | Built-in `--inverse_fold_avoid CP` | Downstream `LigandMPNN` (`--omit_AA CP`; `C_SEQ_PROB_*` is soft only) |
| **Commercial Licence Status** | Code: **BSD-3-Clause**. Weights: **no standalone weights licence file** (UW CoMotion check needed) | **MIT** (both code & weights — cleanest) | **BSD-3-Clause** (code & HF weights; optional AF3 oracle is NC) |
| **Setup / Run Effort on `work`** | Medium: new Py 3.12 env (`rc-foundry[rfd3]`), pin 40-char SHA, fetch weights from `files.ipd.uw.edu`, optional `HBPLUS` | Zero install; must pass `--use_kernels false` and test `.cif` `_struct_conn` via `boltzgen check` | Zero install; must build annotated `.cif` via `AtomWorks` and verify glycan atoms survive generation |

---

## 4. Recommended Next Steps & Open Questions [SUGGESTION]

1. **Test Zero-Install Baselines First (`BoltzGen 0.3.2` + `RFD4-Proteina`):** Before installing new software, validate with `boltzgen check` and a 1–5 design dry run whether a pre-built glycosylated `.cif` (`_struct_conn` preserved) keeps realistic sugar ring geometry in `BoltzGen 0.3.2` (`--use_kernels false`) and `RFD4-Proteina` (`input_as_annotated_cif=true`).
2. **Clear & Install `RFD3` (`RosettaCommons/foundry`) if Glycan Specificity Requires H-Bond / Atom-Level Control:** Pin the `production` 40-char commit SHA, clear RFD3 weight terms for company use, verify `files.ipd.uw.edu` weight download, and verify `HBPLUS` on Ubuntu 20.04 (`glibc 2.31`) if using `select_hbond_acceptor` / `select_hbond_donor`.
3. **Always Pair with Independent Co-Folding & Glycan Scorers:** Regardless of generator, re-sequence with `LigandMPNN` (`--model_type ligand_mpnn`, `HETATM` sugars present, `--omit_AA CP`), co-fold with `Boltz-2` (`constraints: bond`) + `Chai-1` (`>glycan|` + `covalent`) + `OpenFold3` (Apache-2.0), and check carbohydrate ring geometry/contacts with `BojarLab/glycontact` (MIT) and `ReGlyco` (subject to AGPL-3.0 check).

### READ / NOT READ Provenance
* **READ (local):** `scripts/server/install_boltzgen.sh`, `scripts/server/install_boltzgen_weights.sh`, `scripts/design/run_boltzgen_arm.sh`, `configs/design/boltzgen_N624.yaml`, `docs/generator_choice_RFD4_vs_BoltzGen.md`, `docs/tools.md`, `docs/tool_dossiers/rfd4_proteina.md`.
* **READ (public web/GitHub via `search_web`, 2026-11-24 UTC):** `RosettaCommons/foundry` (`models/rfd3/docs/tutorials/binder_design_tutorial.md`, `models/rfd3/docs/input.md`, `models/rfd3/src/rfd3/transforms/pipelines.py`, `LICENSE.md`), `HannesStark/boltzgen` (`v0.3.2` commit `31d9d9b9c72245b4ed6fe8742d6fbf4e1a3552a0`, `src/boltzgen/data/parse/schema.py` PR #218 / lines `2204-2219`, `README.md`, Issue #158).
* **NOT READ (raw line-by-line files):** Sandbox blocks outbound `curl`/`git ls-remote`, so the exact 40-char `RosettaCommons/foundry` commit SHA and line-by-line `DesignInputSpecification` / `schema.py` (`bond`, `leaving_atoms`) line numbers remain unverified here and must be recorded from the cloned/installed source on `work` before production runs.
