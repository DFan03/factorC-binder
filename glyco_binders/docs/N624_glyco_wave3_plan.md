# Scientific Specification: N624 Stage-2 (`N624-G01`) Wave 3 Dry-Run (`arm2`-Native + `bb05` Motif Scaffolding)

**Decision (1 line):** **Launch a `12`-backbone (`~15–20 min` on 1× A100) `Wave 3` dry-run generating directly on `215-aa arm2 + A3G0F` via balanced `1:1` rim+stem `RFD4` Beam (`Arm 3A`, `6` BBs) and clash-free `bb05` interface-preserved motif scaffolding (`Arm 3B`, `6` BBs), evaluated natively in `215-aa arm2` AF3 with soft CTLD/linker clash diagnostics.**

- **Author:** `Pt · Platinum` (`agents/platinum-director/`) | **Date (UTC):** `2026-11-25`
- **Grounded Evidence:** [N624_glyco_overnight_report.md](file://<HOME>/Desktop/protein-design/glyco_binders/docs/N624_glyco_overnight_report.md), [track2a_master.tsv](file://<HOME>/Desktop/protein-design/glyco_binders/results/mc2/track2a_master.tsv), [n624_glyco_mc2.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_glyco_mc2.py), [n624_glyco_bench.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_glyco_bench.py)
- **Scope Guard:** Stage-1 `ready_to_test/N624-B02_2026-11-24/` stays frozen and untouched; zero MS occupancy numbers, server IPs/paths, or raw sequences in repo docs.

---

## 0. `phase_0_sota_tools` — Wave 3 Tool Selection (`BoltzGen` & `Boltz-2` Discarded)
| Pipeline Stage | Selected Tool (`work`) | Wave 3 Role & Rationale | Dossier / Source |
|---|---|---|---|
| **Backbone Generation** | `RFD4-Proteina v0.0.3` (`bc004fe`) + `RFD3` (`rc-foundry==0.2.0`) | `RFD4` step-30 H-bond beam (`Arm 3A`, `9/30` W3 `Δ>=0.15` winner) + `RFD3` dialect-2 motif scaffolding (`Arm 3B`, native variable N-term contig support) | `rfd4_proteina.md`, `rfd3_boltzgen_glycan_dossier.md` |
| **Sequence Design** | `LigandMPNN` + `SolubleMPNN` (`solublempnn_v_48_020.pt`) | `motif_fixed`/full `LigandMPNN` (`--ligand_mpnn_use_atom_context 1`) + pocket-preserved exterior `SolubleMPNN` (`<=6 Å` fixed) + `N:-2.5` sequon rescue (`n=32`) | `n624_glyco_mc2.py` |
| **Refold & Monomer Oracle** | `AF3 v3.0.1` (`CCD+bondedAtomPairs`, `msa_full_data.json` cached) | Direct **`215-aa arm2` (`436–650`)** glyco (`n_pos=189`) & bare AF3 so CTLD–Sushi4 hinge adjusts naturally; `N523`/`N767` decoys + monomer fold | `n624_glyco_bench.py` |
| **Physics & Overath Metrics** | `tmol 0.2.0` (`BSD-3`) + Python `SC` + `ipSAE` + `ReGlyco` | GPU `tmol` relax (`asn_res_id=189`, `param_db=ctx.parameter_database`) + `SC` (`r=0.9564`) + `ipSAE_min` (`glyco_ipSAE_total`) + `E/dSASA×100` | `n624_glyco_physics.py`, `reglyco_glycoshape.md` |

---

## 1. `hypothesis` — Scientific Directives & Unit of Independence
- **Core Bottleneck Addressed:** Overnight Waves 1–4 showed `0/18` `Sushi4`-only designs survived `215-aa arm2` competition (`0.02–0.15`), while Wave 5 (`af3_hall` in `arm2`) hit `arm2=0.4200` but lost monomer fold (`70.7`) or leaked `N523` (`0.42`). Wave 3 fixes this at diffusion step 0:
  - **H1 (`arm2`-Native Generation, Arm 3A):** Diffusing directly on `215-aa arm2 + A3G0F` with **balanced `~1:1` Sushi4 rim + proximal stem hotspots** (correcting Track 2B's `~4:1–6:1` sugar skew) eliminates CTLD-face drift while preserving `arm2` retention (`>=0.45`).
  - **H2 (`bb05` Clash-Free Interface Rescue, Arm 3B):** `bb05_p2_lmpnn2` (`glyco=0.7500, Δ=+0.4800, ipSAE_min=0.5959, SC=0.6885, 4/4 pan_glyco`) has `22/24` (`91.7%`) interface residues (`0` clashes `<2.5 Å` on `B25–66` and `B26–43`), with all `44` `<2.5 Å` clashes confined to N-term `res 6, 8, 9, 12` (`arm2 132–138` linker + `2` pairs at `res 10`). Re-diffusing `B1–24` (or scaffolding `B26–43`) in `arm2 + A3G0F` preserves glycan affinity while removing linker clashes.
  - **H3 (Soft CTLD/Linker Tolerance):** Replacing rigid-graft `0/0` rejection with continuous diagnostics (`rigid_neck_hv25`, `rigid_ctld_hv25`) allows free `215-aa arm2` AF3 hinge adaptation + Overath metrics to judge physical viability.
- **Unit of Independence:** `parent_backbone_id` (`12` independent dry-run backbones: `6` Arm 3A + `6` Arm 3B). Zero silent cohort drops.

---

## 2. Two Dry-Run Arms (`12` Backbones, `~15–20 min` on 1× A100 80GB)
Target input: `targets/af3_out/arm2_a3g0f/arm2_a3g0f_model.cif` (`Chain A = 1–215`, `Asn624 = A189`, `A3G0F = chains C–K`).

### Arm 3A — `arm2`-Native Balanced `1:1` Rim+Stem `RFD4` Beam (`6` BBs)
- **Contig & Conditioning:** `insert_expandable_segment(60..100 aa, chain B)`, `C_SEQ` on `A1–215` + `C–K`, `C_CRDGRP=1` on `A1–215` backbone (`N,CA,C,O`), `C_CRD` / `C_CRDGRP=0` on glycan heavy atoms `C–K`.
- **Balanced `~1:1` Hotspots (`C_HOT`, Dedicated Wave-3 Builder — Do NOT Reuse Sugar-Skewed `mc2` Defaults):**
  - **Sushi4 Rim (`~12–14` atoms):** `arm2` 1-based **`163, 164, 187, 188, 191, 192, 193`** (= UniProt `598, 599, 622, 623, 626, 627, 628`; omit `N624=189` and `G625=190`), picking up to `2` outermost sidechain heavy atoms per residue (`~12–14` atoms; CA fallback only if Gly).
  - **Proximal `A3G0F` Stem (`~10–12` atoms):** Chains **`C` (`NAG1`), `D` (`NAG2`), `E` (`FUC`)** atoms `O7, N2, O3, O6` (`C`: `4`, `D`: `4`, `E`: `O3` + `O2/O4` = `2–3` -> `10–11` atoms; `FUC` lacks `O6/O7/N2`).
- **Sampling & Dedup:** `inference_experiment=sm_binder_hbond_search`, `recycle_strategy=high/midpeak`, `compile_lengths=null`; deduplicate `_rep<k>_` via `dedup_rfd4_beam_cifs_by_rep` to `1` best CIF per replicate (`6` unique BBs).

### Arm 3B — `bb05` Interface-Preserved Motif Scaffolding (`6` BBs)
- **Graft Prep:** Kabsch-align `bb05_p2_lmpnn2` onto `arm2_a3g0f_model.cif` over `63-aa Sushi4` (`arm2 139–201`, expected `RMSD ~0.42 Å`), verify `0` contacts `<2.5 Å` on `B25–66` and `B26–43`, and omit clashing `B1–24`.
- **Arm 3B-RFD3 (`4` BBs, `dialect: 2`, `ligand: "C1,D1,E1,F1,G1,H1,I1,J1,K1"`):**
  - **`bb05_c25_66` (`2` BBs):** `contig: "18-38,B25-66,/0,A1-215"` (preserves `42-aa` `B25–66` + `res 26–43` interface; diffuses `18–38 aa` N-term).
  - **`bb05_h26_43` (`2` BBs):** `contig: "18-36,B26-43,18-36,/0,A1-215"` (preserves `18-aa` core helix `B26–43`; diffuses flanking bundle).
  - Preserve `bb05` motif coords (`infer_ori_strategy: "hotspots"` on `B26–43` + `C–E` stem).
- **Arm 3B-RFD4 (`2` BBs -> Automatic `+2` `RFD3` Fallback):** Test `RFD4` motif scaffolding on `arm2 + A3G0F + B25–66` (`C_CRDGRP` + `C_SEQ` on `B25–66` + N-term `18–38` segment). If `RFD4 v0.0.3` rejects an expandable N-terminal segment on an existing chain, auto-route those `2` BBs to `RFD3` (`+1` `bb05_c25_66`, `+1` `bb05_h26_43`).

---

## 3. Sequence Design (`LigandMPNN` + `SolubleMPNN`, `~36–48` Total Sequences)
- **Global Sequence Hygiene (Hard Pre-AF3 Gate):** `0 Cys`, `0 Pro`, `0 N-X-S/T` sequon (vital at `B26=E, B27=T` junction where terminal `N` forms `NET`!), `Ala <= 0.25`, `max_hydropatch <= 5`, `net_charge in [-8, +8]`. Auto-run `N:-2.5` sequon-rescue pass (`n_samples=32`, `T=0.15`) whenever `< target_n` pass.
- **Arm 3A (`18–24` seqs, `3–4`/BB):** `2` full `LigandMPNN` (`--ligand_mpnn_use_atom_context 1`, `--pack_side_chains 1`) + `1–2` pocket-preserved exterior `SolubleMPNN` (`pocket <= 6.0 Å` fixed via `--fixed_residues`).
- **Arm 3B (`18–24` seqs, `3–4`/BB):**
  - **`motif_fixed` `LigandMPNN` (`1–2`/BB):** Dynamically map preserved `bb05` motif residues (`B26–43` interface contact positions in generated Chain `B`) to `1-based` fixed residues (`--fixed_residues`), redesigning ONLY the newly diffused scaffold (`B1..L_N` etc.).
  - **Full `LigandMPNN` (`1`/BB)** + **pocket-preserved exterior `SolubleMPNN` (`1`/BB)** (`pocket <= 6.0 Å` fixed).

---

## 4. Direct `215-aa arm2` AF3 Evaluation, Soft Clash Diagnostics & Dry-Run Exit Gate
- **O1 (`arm2 + A3G0F` AF3, `target_n624_1based = 189`, `msa_full_data.json` cached):** Predict all `~36–48` sequences (`modelSeeds=[1]`). Record `rigid_neck_hv25` (`arm2 130–138`) and `rigid_ctld_hv25` (`arm2 1–129`) as continuous diagnostics — **never drop on rigid-graft clashes**. Compute `sushi4_rim_residues` strictly on `arm2 139–201`, plus separate `arm2_neck_contacts`, `arm2_ctld_contacts`, and `sushi4_aligned_core_rmsd` (`139–201` aligned).
- **O2 (`arm2 bare` AF3):** Predict top `16` (`>= 6` per arm) from O1 to compute `arm2_delta_ipTM`, `arm2_delta_ipSAE`.
- **Top `6–8` (`arm2_glyco_ipTM >= 0.35` or highest `arm2_delta_ipTM`) Physics & Decoys:**
  - `tmol 0.2.0` relax (`asn_res_id=189`, `expected_n_sugars=9`) + post-relax `glyco_stereo_ok` + `sc_python` + `glyco_ipSAE_total` (`ipSAE_min`) + `tmol_E_per_dSASA_x100` (`E_int` / `biotite_dSASA × 100`) + `N523`/`N767` `A3G0F` AF3 decoys + monomer AF3 (`mono_plddt`, `mono_rmsd`) + optional `ReGlyco` (`offset=+435` on `arm2`).
- **Dry-Run Exit Gate (Pause for User `go` Before Scale-Up):**
  - [ ] Pipeline completes cleanly (`0` silent drops, `100%` `0 Cys/0 Pro/0 sequon`, valid `glyco_stereo_ok` on `arm2` `n=189`).
  - [ ] **`>= 1` candidate** achieves **`arm2_glyco_ipTM >= 0.45`**, **`arm2_delta_ipTM >= +0.15`**, **`glycan_contacts_45 >= 5`**, **`ipSAE_min >= 0.25`** (trending toward `>= 0.40`), and **`decoy_n523_iptm <= 0.35`**.
