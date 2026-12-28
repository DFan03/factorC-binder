# `factorC-binder` — Glycan-Aware Protein Binder Design for Factor C

> Designing N-glycosylation-sensitive protein binders that distinguish bare vs. glycosylated Factor C (`P28175`) epitopes and selectively recognize tri-antennary `A3G3F` glycoforms via intact-context `RFD4-Proteina`, `SolubleMPNN`, `ReGlyco`, and `AF3`.

---

## The Problem

Recombinant *Tachypleus tridentatus* Factor C (UniProt `P28175`, `994 aa` mature) is the core biosensor enzyme in animal-free lipopolysaccharide (LPS) detection assays, where enzymatic activity tracks N-glycan occupancy at key sites (`N523`, `N624` on Sushi 4, `N767`). Designing protein binders against a specific N-glycosylation site faces two classic computational traps:

1. **Truncated-target vacuum-packing:** Designing against an isolated `63-aa` Sushi 4 domain (`574–636`) produced high in-silico pass rates (`11.8%` RFD4 survival), yet **`95.9%` of v1 designs collided with the `565–573` N-neck / CTLD** when grafted back onto intact `994-aa` Factor C.
2. **Terminal tag & homodimer failure:** Unvalidated `His6` or `SUMO-His` fusions can sterically disrupt compact binder interfaces, while single-chain multivalent lectins risk `apo` self-association or off-target binding to core fucose (`87.6–97.3%` occupancy) instead of `A3G3F`.

---

## How This Pipeline Solves It

- **Intact-Context Backbone Generation (`arm2`):** Generating `60–100 aa` backbones with `RFD4-Proteina` against the multi-domain `arm2` (`436–650`, `215 aa`) construct with interior hotspots (`598–628`) eliminates neck/CTLD clashes by construction.
- **SolubleMPNN + Strict Hygiene:** Enforces `0 Cys / 0 Pro / 0 N-X-S/T` sequons and `Ala <= 25%` before complex refolding.
- **Pre-Filter `tmol` FastRelax:** All steric, H-bond, SASA (`N624` burial `>= 0.75`), and interface checks run strictly on saved `tmol` FastRelax coordinates (zero raw-ML coordinate fallback).
- **Quadrivalent `A3G3F` AND-Gate & Glycan Blocking:** Stage-1 bare-epitope binders are screened with `ReGlyco` across `6` glycoforms (`0/6` clash = blocked upon glycosylation), while Stage-2 glycan-aware binders combine `3x` terminal-Gal lectin pockets with `1x` weak polar `Sushi 4` site-lock foot (`Kd 200–1000 uM`) and `apo 2x` homodimer rejection (`ipSAE < 0.30, ipTM < 0.25`).
- **Locked Gate Governance (`v1.0`):** Single-source-of-truth thresholds live in [`config/gates_factorc_v1_0_locked.yaml`](config/gates_factorc_v1_0_locked.yaml) and auto-render into `config/` gate schema via `scripts/render_gates_doc.py`.

---

## Workflow Overview

```mermaid
flowchart TD
    A["1. Multi-Predictor Target Audit (AF3, Chai-1, Boltz-2 on Intact Factor C)"] --> B["2. Intact-Context RFD4-Proteina (arm2 436-650, 60-100 aa)"]
    B --> C["3. SolubleMPNN Redesign (0 Cys / 0 Pro / 0 N-X-S/T)"]
    C --> D["4. AF3 Complex + Monomer Fold Gate + tmol FastRelax"]
    D --> E["5. ReGlyco Glycan-Block & Intact 994-aa CTLD Competition"]
    E --> F["6. Terminal SUMO-His / His6 AF3 & Explicit-Solvent MD"]
    F --> G["7. Matched -ctl Negative Controls & AA-Only Wet-Lab Panel"]
```

<p align="center">
  <img src="docs/img/sushi4_sushi5_aligned.png" alt="Factor C Sushi4-Sushi5 Multi-Predictor Alignment" width="48%" />
  <img src="docs/img/hotspot_N624.png" alt="Factor C N624 Local CA RMSD Cross-Predictor Matrix" width="48%" />
</p>
<p align="center"><em>Cross-predictor structural agreement across AFDB, AF3, Boltz-2, and Chai-1 around Factor C N624 (local CA RMSD &lt;= 0.7 Å).</em></p>

---

## What Makes It Different

1. **Controlled `SolubleMPNN` vs. `ProteinMPNN` Ablation:** Tested head-to-head on identical `45` `arm2` backbones rather than assumed.
2. **Pre-MPNN vs. Post-MPNN Benchmark:** Quantified unmodified `0-Cys` RFD4 sequences (`v4_rfd4raw`) directly against `SolubleMPNN` (`v4_big`).
3. **Tag-Polarity Oracle Validation:** Every delivered construct (`N-His6` vs. `C-His6` vs. `SUMO-His`) is explicitly refolded with its expression tag and paired with an interface-scrambled `-ctl` control.

---

## Results & Efficiency

### `N624` Stage-1 Evolution (`v1 -> v4` + `SUMO-His`, `9,420` RFD4 Backbones, `9,359` Untagged AF3 Complexes)

Source: [`docs/archive_pre_v3_2026-12/N624_CONCLUSION_REPORT.md`](docs/archive_pre_v3_2026-12/N624_CONCLUSION_REPORT.md) & `docs/` reports

| Cohort | Generator & Context | Sequence Engine | AF3 Complexes | Intact-Buried (`>=75%`) | Final Winners | Key Efficiency Gain |
|---|---|---|---:|---:|---:|---|
| **v1** | `RFD4` on truncated `Sushi4` (`574–636`) | `ProteinMPNN` | `7,704` | `4` neck-clean | `2` (`BB01-A`, `BB02-A`) | Baseline; `95.9%` collided with `565–573` neck/CTLD |
| **v2** | `RFD4` on intact `arm2` (`436–650`) | `ProteinMPNN` | `223` | `2` (`0.90%`) | `1` (`BB23-A`, `0.45%`) | **`14×` intact cleanliness** (`57.7%` vs `4.1%`); `60–100 aa` **`2×` yield** (`26.0%` vs `12.0%`) |
| **v3** | Same `45` `v2` `arm2` survivors | Native / C-P repair | `71` | `0` (`0.0%`) | `0` (`0.0%`) | Proved full MPNN redesign is required at small BB count |
| **v2_soluble** | Same `45` `v2` `arm2` survivors | **`SolubleMPNN`** | `268` | `5` (`1.87%`) | `3` shipped | Head-to-head: **`+20%` clean seqs**, **`2.5×` buried**, **`4×` CTLD-resistant** |
| **v4_big** | `RFD4` `arm2` (`1,050` BBs -> `230` surv., `21.9%`) | **`SolubleMPNN`** | `900` | **`27` (`3.00%`)** | **`9` (`1.00%`)** | **`27/27`** monomer OK, **`27/27`** `ReGlyco 6/6` blocked |
| **v4_rfd4raw** | `193` `0-Cys` pre-MPNN `v4` BBs | Unmodified `RFD4` | `193` | `4` (`2.07%`) | `1` (`RFD4-25A`, `0.52%`) | `SolubleMPNN` gives **`9×` higher** final winner yield (`9` vs `1`) |
| **histag_full** | `17` candidates + `16` `-ctl`s | 3-oracle tag rescue | `216` + `27` Stg-5 | `16/17` strict | **`16` + `16` `-ctl`** | `96/96` ReGlyco blocked; `16/16` `-ctl` verified inert |

### Additional Verified Wave Timings & Milestones
- **`SUMO-His` AF3 Validation (`2026-12-10`):** **`136/136` seeds (`680` models, `0` failures, `VERDICT: ACCEPTED`)** locking `2 Ulp1 + 20 TEV` constructs (`9/9` matched pairs).
- **Wave 11 Phase 3 (`2026-11-29`, `glyco_binders/docs/WAVE11_PHASE3_OVERNIGHT_REPORT_2026-11-29.md`):** `11,233 s` (`3.12 hr`) constrained `AF3H` search + `2,330.2 s` (`38.8 min`) 16-check final validation suite; negative blank `T4_blank_125aa` rejected cleanly at step `30` (`0.0433 < 0.20`).

---

## Quick Start

```bash
# 1. Verify locked v1.0 gate doc parity & control-plane status (login node safe)
python3 scripts/render_gates_doc.py --check
python3 scripts/ops.py status

# 2. Enqueue GPU runs via the shared multi-GPU fleet queue (work / cloud / Colab)
python3 ~/.gemini/skills/it-ops/scripts/gpu_fleet_queue.py enqueue \
  --job-id factorc_af3_batch \
  --job-type af3 \
  --vram-mib 16000 \
  --command "python3 scripts/design/n624_v4.py --gpu {gpu_id}"

# 3. Run unit & control-parity tests on the compute server (never on login node)
ssh <GPU_HOST> "cd <DATA_ROOT>/protein-design/factorC-binder && pytest tests/test_control_symmetry.py"
```

---

## Repo Layout

```text
factorC-binder/
├── AGENTS.md                        # Project governance & auto-generated v1.0 gate table
├── config/gates_factorc_v1_0_locked.yaml  # Single frozen gate authority
├── project_paths.json               # Two-Plane control vs. work deliverable paths
├── scripts/
│   ├── factorc_gates.py             # Locked YAML loader & fail-closed guards
│   ├── render_gates_doc.py          # Deterministic gate table renderer (--check)
│   ├── ops.py                       # Status, checkpoint, server sync & deliverable staging
│   ├── design/                      # N624 v1–v4, glyco waves, ReGlyco & intact-graft scripts
│   ├── colab/ & server/             # Distributed Colab & work runner scripts
│   └── archive_deprecated_rfd3/     # Deprecated RFD3 scripts (kept isolated)
├── glyco_binders/
│   ├── scripts/ & tests/ & configs/ # Multivalent A3G3F AND-gate design & scoring modules
├── docs/                            # HANDOFF.md, analysis notes & docs/img/ figures
└── tests/                           # Control symmetry, firewall & gate unit tests
```

---

## License

Released under the [MIT License](LICENSE).
