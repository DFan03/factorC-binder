# N624 v4 Production Design Plan (`arm2` 60–100 aa + SolubleMPNN + Strict Buried-Binding Gate)

**Recommendation: Run a 20-backbone (~10–12 min) dry run (`MODE=dryrun`), then upon approval launch Option B (`MODE=big`: 1,200 `arm2` RFD4 backbones -> up to 1,600 SolubleMPNN sequences on clean `Sushi4`, ~9.0 h overnight).**

---

## 1. Scale Options & Calibrated Funnel Yields

All throughput and yield projections are calibrated directly from measured A100 server performance in `2026-11-23_N624_v2_sprint` (`60–100 aa` `arm2` survival = `26.0%`; RFD4 `arm2` = `21.3 s/BB` at `GEN_W=6`), `s4_rescue` (clean `Sushi4 574–636` AF3 = `3.8 s/complex` at `AF3_W=4`), and `2026-11-23_N624_v2_soluble` (SolubleMPNN = `5.96` clean seqs/BB, `1.9%` intact-buried pre-passer rate, `4/5` CTLD-competition retention among `SASA >= 75%` passers).

| Option | RFD4 `arm2` BBs (`60–100 aa`) | Est. Raw Survivors (`26%`) | `MAX_SURV` Cap | Est. Clean SolubleMPNN Seqs (`5.96/BB`) | `MAX_AF3` Cap | Est. Intact-Buried Pre-Passers (`~1.9%`) | Est. `v4_buried_intact_pass` (`~0.8–1.2%`) | Est. CTLD-Resistant Hits (`arm2`) | Est. Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dry run** (`MODE=dryrun`) | 20 (`2 × 10`) | ~5 | 8 | ~30–48 | 48 | 0–2 | 0–1 | 0–1 | **~10–12 min** |
| **Option A** (Conservative) | 800 (`16 × 50`) | ~208 | 250 | ~1,240 | 1,600 | ~24 | ~10–15 | ~6–12 | **~6.2 h** |
| **Option B (Recommended)** (`MODE=big`) | **1,200 (`24 × 50`)** | **~312** | **250** | **~1,490** | **1,600** | **~28** | **~12–18** | **~8–15** | **~9.0 h** |
| **Option C** (Max overnight) | 1,600 (`32 × 50`) | ~416 | 300 | ~1,600 | 1,600 | ~30 | ~13–20 | ~9–16 | **~11.6–12.0 h** |

---

## 2. Exact 7-Stage Pipeline & Strict Buried-Binding Enforcement

Files:
- Config: [rfd4_N624_v4.yaml](file://<HOME>/Desktop/protein-design/configs/design/rfd4_N624_v4.yaml)
- Pipeline logic: [n624_v4.py](file://<HOME>/Desktop/protein-design/scripts/design/n624_v4.py)
- Resumable runner: [run_n624_v4.sh](file://<HOME>/Desktop/protein-design/scripts/design/run_n624_v4.sh)

| Stage | Input -> Output | Settings & Hard Gates |
|---|---|---|
| **1. `prep`** | `full_bare_model.cif` -> `arm2/spec.yaml` | `arm2` (`436–650`, 215 aa: CTLD + N-neck + Sushi4 + C-flank); intact-SASA hotspots (`598,599,622,623,624,626,627,628`); binder contig **`60-100 aa`**. |
| **2. `gen`** | `arm2/spec.yaml` -> `shard*/complexes/*.pdb` | RFD4-Proteina (`seeds 7001..7000+NSHARDS`, `batch_size=5`, `GEN_W=6` in `big`, `2` in `dryrun`). |
| **3. `filter`** | Raw complexes -> `survivors_v4.tsv` | Raw geometry (`bond_ok & chiral_ok & clash_ok & sse_ok & rg_ratio <= 1.5`) + `n_c45 >= 1` + **`n624_buried_frac >= 0.75`** + **4-model `intact_clash_ok == 1`** (`af3_full`, `af3_ctld`, `boltz_ctld`, `af3_s4s5`). |
| **4a. `mpnn` + `af3in`** | `survivors_v4.tsv` -> `designs_v4.tsv` + `af3_in/*.json` | **SolubleMPNN-only** (`--model_type soluble_mpnn`, `solublempnn_v_48_020.pt`), `T=0.15`, `n_seqs=12`, `--omit_AA CP`, `--bias_AA "C:-100,P:-100,A:-0.5"`, hard `0 Cys / 0 Pro` assertion, `Ala <= 0.25`, `0 N-X-S/T` sequon, `keep_per_bb = 8`, round-robin across ranked survivors up to `MAX_AF3`. AF3 target = clean `Sushi4` (`574–636`, 63 aa) with cropped unpaired MSA. |
| **4b. `af3`** | `af3_in/*.json` -> `af3_out/` | AF3 complex refold on clean `Sushi4` (`574–636`, `AF3_W=4`). |
| **5. `score`** | `af3_out/` -> `master_v4.tsv` + `relaxed/*.pdb` | **Pre-relax gate (NO unburied `gate2` bypass):** `intact_clash_ok == 1` & `n_c45_unrelaxed >= 1` & `n624_buried_unrelaxed >= 0.60`, sorted by `ipsae_min`, `iptm`, `-min_ipae`, capped at `MAX_RELAX` (`80` in `big`, `15` in `dryrun`).<br>**`tmol FastRelax` (`lo=574, hi=636`)** runs **BEFORE** final filtering.<br>**Hard post-relax gate (`v4_buried_intact_pass`):** `fold_proxies_ok == 1` & `bind_pass == 1` (**`n624_buried_frac >= 0.75`**, `n_c45 >= 1`, `E_n624_10A < 0`) & `intact_clash_ok == 1`. **Non-passers stop here.** |
| **6. `mono`** | `v4_buried_intact_pass == 1` -> `af3_mono_out/` | AF3 unbound monomer fold self-consistency (`mono_plddt >= 80.0`, `mono_rmsd_to_bound <= 2.0 A` -> `mono_fold_ok == 1`). |
| **7a. `ctld`** | `v4_buried_intact_pass == 1` -> `af3_arm2_out/` | AF3 `arm2` (`436–650`, CTLD+Sushi4) competition test; **`arm2_stays_on_n624 == 1`** requires **`arm2_n_c45 >= 2`** and **`arm2_n624_buried >= 0.75`**. |
| **7b. `reglyco`** | `reglyco_targets.txt` -> `reglyco/scores.tsv` | ReGlyco v2 (`reglyco_score.py --auto-uniprot-624`, cached offline) strictly on `v4_buried_intact_pass == 1` passers. |
| **7c. `pse`** | `pse_targets.txt` -> `passers_pse/` + `whole_enzyme_pse/` | Renders relaxed `Sushi4` `.pse` (`render_complexes.py --no-png`) and whole-enzyme grafted `.pse` (`render_whole_enzyme_graft.py`, when present) **ONLY** for `v4_buried_intact_pass == 1 and mono_fold_ok == 1`. |
| **7d. `report`** | `master_v4.tsv` + `timings.tsv` -> `V4_REPORT.md` | Full funnel, wall times, SolubleMPNN stats, and ranked CTLD-resistant winners. |

---

## 3. Evolution & Key Methodological Changes (`v1 -> v2 -> v3 -> v4`)

| Version | Target / Generation | Sequence Design | AF3 Refold & Pre-Relax Gate | Post-Relax & Follow-Up Filtering | Experimental Evidence Driving Next Version |
|---|---|---|---|---|---|
| **v1** (`2026-11-20_N624_big`) | `Sushi4` (`574–636`, 63 aa) RFD4 (`8,000` BBs) | Vanilla ProteinMPNN (`T=0.1/0.2`, `0 C/P`) | `Sushi4` (`574–636`), all designs relaxed | `both_pass@0.7` (`200`), `rfd4_pass` (`66`); no intact clash screen, no sequon filter, no monomer/CTLD check | Whole-enzyme graft audit: **94–98% collided** with N-neck (`565–573`) / CTLD because hotspots included `574,575`; `3/4` intact picks (`BB01-A`, `BB02-B`, `BB12-B`) lost or weakened N624 binding when CTLD was present (`arm2`). |
| **v2** (`v2_dryrun`, `v2_sprint`, `s4_rescue`) | `arm2` (`436–650`, 215 aa) RFD4 + intact-SASA hotspots (`598–628`); `60–100 aa` vs `70–120 aa` | Vanilla ProteinMPNN + `Ala <= 0.25` + `0 N-X-S/T` sequon filter | `v2_dryrun`: `arm2` AF3 (`0/24` on-site); `v2_sprint`: `arm1` (`565–650`) AF3 (`209/223` off-site); `s4_rescue`: clean `Sushi4` (`574–636`) AF3 | `tmol FastRelax` + `intact_clash_ok` + monomer AF3 + `arm2` CTLD competition. Produced `BB23-A` (`arm2_shard5_binder_10_s9`, 64 aa) | `arm2` RFD4 raised intact-clash-clean rate **14×** (`57.7–60%` vs `4.1%` in v1). `60–100 aa` doubled raw survivor yield vs `70–120 aa` (`26.0%` vs `12.0%`) and yielded `100%` of on-site AF3 hits. Removing `565–573`/`637–650` decoy tails in AF3 (`Sushi4 574–636`) rescued `BB23-A`, while `arm2` competition verified CTLD resistance. |
| **v3** (`2026-11-23_N624_v3_native`) | Same `45` `v2_sprint` `arm2` BBs (`71` seqs) | Native RFD4 co-designed seqs (`g1`, `g2a`) or targeted MPNN point repair of `P`/`C` only (`g2b`, `g3`) | Clean `Sushi4` (`574–636`) AF3 | Same intact & on-site gates | **0/71 qualifying intact on-site hits** (`0/71` satisfied `intact_clash_ok == 1 & n_c45 >= 1`), proving full MPNN redesign is essential over native RFD4 sequences or point-repaired `C/P` variants. |
| **v2_soluble** (`2026-11-23_N624_v2_soluble`) | Same `45` `v2_sprint` `arm2` BBs (`540` raw -> `268` clean seqs) | **SolubleMPNN** (`solublempnn_v_48_020.pt`, `T=0.15`, `0 C/P`, `Ala <= 0.25`, `0 N-X-S/T`) | Clean `Sushi4` (`574–636`) AF3 | Initially reused `s4_rescue` `gate2` bypass (relaxed `1` unburied clashing decoy `_sol11`); patched to enforce buried-binding strictly | Head-to-head vs standard ProteinMPNN on identical BBs: SolubleMPNN gave **+20% clean non-sequon seqs** (`268` vs `223`), **2.5× intact-buried (`>=75%`) passers** (`5` vs `2`), **2× `both_pass_0.7`** (`2` vs `1`), and **4× CTLD-resistant buried hits** (`4` across `2` BBs vs `1`), without raising off-site decoy scores. |
| **v4 (This Plan)** (`n624_v4.py` / `run_n624_v4.sh`) | **`arm2` (`436–650`) RFD4 @ `60–100 aa`** (`1,200` BBs in `big`, `20` in `dryrun`; seeds `7001+`) | **SolubleMPNN-only** (`0 C/P`, `Ala <= 0.25`, `0 N-X-S/T`, `T=0.15`, `keep<=8/BB`, round-robin cap) | Clean `Sushi4` (`574–636`) AF3; **strict pre-relax gate (`intact_clash_ok==1 & n_c45>=1 & bur>=0.60`, NO `gate2` bypass)** | **`tmol` before filtering** -> **hard `v4_buried_intact_pass`** (`fold_proxies_ok & bind_pass@0.75 & intact_clash_ok`); **tightened `arm2` CTLD gate (`c45>=2 & bur>=0.75`)**; non-passers **never** enter downstream/PSE | Synthesizes every validated lesson: intact `arm2` 60–100 aa backbone yield (`26%`), SolubleMPNN sequence quality & hit multiplier (`2.5–5×`), clean `Sushi4` AF3 docking without hydrophobic interdomain decoys, and zero unburied/clashing leakage into `passers_pse/` or `whole_enzyme_pse/`. |
