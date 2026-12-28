# Cloud Computing Proposal Benchmark & Measured Compute Report

**Date:** `2026-12-02 13:16 CST` (`2026-12-02T05:16Z UTC`)  
**Scope:** End-to-end empirical compute audit (`work` on-prem server + Google Colab fleet) and cloud hardware sizing benchmark for Factor C (`UniProt P28175`) bare-protein (`N624-B02`) and glycoform-specific multivalent (`N624-G01`) binder campaigns.  
**Data Tagging Convention:**
- **`[Measured]`**: Directly observed in our repository logs, `timings.tsv`, `done/*.json`, `explicit_md_run.log`, `state.csv`, `colab_cu_ledger.json`, or `nvidia-smi` / `lscpu` outputs on `work`.
- **`[Spec-Sheet]`**: Official NVIDIA hardware specifications (VRAM, memory bandwidth, dense FP16/BF16 Tensor TFLOPS).
- **`[Benchmark-Estimated]`**: Scaled from our `[Measured]` `A100-40GB` / `A100-80GB` / `G4` / `L4` / `T4` kernels using roofline compute-vs-bandwidth laws and verified framework constraints.

---

## Executive Summary

1. **Cumulative Project Compute Mined (`[Measured]`):**
   - **On-Premises Server (`work` — `1× NVIDIA A100-SXM4-80GB` + `2× Intel Xeon Platinum 8558P`, `96 cores / 192 vCPUs`, `1.0 TiB RAM`, `17 TB` `/data`):** Executed `125` run directories producing `21,219` CIF structures and `24,920` AlphaFold 3 (`AF3`) predictions across `~102.3` active GPU-hours (`~59.5 h` Bare-Protein Waves 1–11; `~42.8 h` Glyco/Multivalent Waves 12–16 + Fixed-Head Trimer).
   - **Google Colab Fleet (`wave15_multivalent_s4lock` unified pool + earlier Wave 10–14 runs):** Completed `193` pooled jobs (`0` failed) totaling `71.45` net job GPU-hours (`113.66` gross allocated VM-hours in `pool_events.jsonl`), plus `~24` GPU-hours across standalone Wave 11–14 Colab runs and the Wave 10 `400`-BB M2 swarm. Total measured Colab burn from `2026-11-29` to `2026-12-02 13:16 CST` is **`778.61 CU`** (`2,602.79 → 1,824.18 CU`; `709.83 CU` logged in `colab_cu_ledger.json` across `Nov 30–Dec 02`).
2. **Standardized Unit (`1 DCU = 1.0 A100-40GB GPU-hour`):** Because `AF3`/`RFD4` scale with Tensor TFLOPS + HBM/GDDR bandwidth while explicit-solvent `OpenMM` MD is strictly memory-bandwidth-bound (`GB/s`), every card requires separate `ML DCU` and `MD DCU` conversion factors.
3. **End-to-End Campaign Cost (`DCU`):**
   - **Pipeline A (Bare-Protein Binder):** **`58.2 DCU`** (`25.7 DCU_ML` + `32.5 DCU_MD` for `5× 50 ns` MD) → **`45.8 h`** on `1× RTX 5090` (`11.4 h` on `4×`), vs **`67.8 h`** on `1× L40S` (`17.0 h` on `4×`), vs **`150.7 h`** on `1× L4` (`37.7 h` on `4×`, with large-AF3 spill).
   - **Pipeline B (Multivalent / Glycoform-Specific Binder):** **`152.0 DCU`** (`72.0 DCU_ML` + `80.0 DCU_MD` for `10× 50 ns` MD) → **`120.6 h`** on `1× RTX 5090` (`30.2 h` on `4×`), vs **`175.2 h`** on `1× L40S` (`43.8 h` on `4×`), vs **`394.6 h`** on `1× L4` (`98.6 h` on `4×`, excluding large-AF3 OOM/spill).
4. **Recommended Cloud Fleet:** **`2–4× RTX 5090 (32 GB GDDR7)`** (with `AF3 v3.0.2+` / CUDA `12.8+` / Tokamax) OR **`2–4× L40S (48 GB)`** as primary workhorse + **`1×` on-demand `A100-80GB` or `RTX PRO 6000 Blackwell (G4 96 GB)`** for `1,400–2,048+` token intact-enzyme AF3 complexes + **`1×` `32–64` physical core NVMe node** (`>= 2 TB` local SSD) for `627 GB` AF3 genetic DBs, Rosetta relax, and ReGlyco. Reject **`11 GB` vGPU L40 slices**, **`T4 16 GB`**, and **`Colab H100` (`~18 CU/hr`)**.

---

## 1. Our Actual Measured Compute To Date (`work` + `Colab`)

### 1.1 Hardware Inventory (`work` Server & Colab Tiers)

| Platform / Node | GPU Hardware | VRAM | CPU / System RAM | Local Storage | Primary Role in Project |
|---|---|---:|---|---|---|
| **`work` (On-Premises)** `[Measured]` | `1× NVIDIA A100-SXM4-80GB` | `81,920 MiB` (`80 GB` HBM2e) | `2× Intel Xeon Platinum 8558P` (`96 cores / 192 vCPUs`), `1.0 TiB` RAM | `17 TB` RAID (`/data`, `2.6 TB` used, `14 TB` free) | RFD4, Soluble/LigandMPNN, AF3 (`<=2,048` tok), AF3H, Rosetta/tmol relax, ReGlyco |
| **Colab `G4`** `[Measured]` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `95.59 GB` (`96 GB` GDDR7) | Cloud VM | Ephemeral + Google Drive cache | Flagship explicit-solvent `OpenMM 8.6.1 CUDA` `50–100 ns` MD (`~6.7–10 CU/hr`) |
| **Colab `A100`** `[Measured]` | `NVIDIA A100-SXM4-40GB` (`sm_80`) | `40.0 GB` HBM2 | Cloud VM | Ephemeral + Drive (`af3_colab_cache`, `rfd4_cache`) | Thick-core `RFD4-Proteina` (`~3×` vs L4), `AF3` (`<=1,536` tok), `AF3H` (`~7–13 CU/hr`) |
| **Colab `L4`** `[Measured]` | `NVIDIA L4` (`sm_89`) | `22.49 GB` (`24 GB` GDDR6) | Cloud VM | Ephemeral + Drive cache | Parallel `AF3` (`<=1,024` tok; unified mem `3.2` spill), `RFD4`, fallback MD (`~2.4 CU/hr`) |
| **Colab `T4`** `[Measured]` | `NVIDIA Tesla T4` (`sm_75`) | `15.0 GB` (`16 GB` GDDR6) | Cloud VM | Ephemeral | Legacy/retired (`OOM >1,024 tok`, no BF16; replaced unconditionally, `~1.2 CU/hr`) |
| **Colab `TPU v6e-1`** `[Measured]` | `TPU v6e-1` | — | Cloud TPU VM | Ephemeral | `521` probe attempts (`351` consecutive shortages), **`0` completed jobs** (unavailable) |

---

### 1.2 On-Premises `work` Compute Across Both Campaigns (`[Measured]`)

Counts below are aggregated directly from `<DATA_ROOT>/pd/runs/` (`125` run directories), `timings.tsv` files (`43` runs totaling `38.55 h`), and run logs (`<DATA_ROOT>/logs/`, `results/*/*_REPORT.md`, `glyco_binders/docs/*_REPORT*.md`):

| Campaign Cohort | Run Dirs | Generated CIFs | AF3 `summary_confidences.json` | Measured Active Compute (`h`) | Key Workloads & Measured Benchmarks (`A100-SXM4-80GB`) |
|---|---:|---:|---:|---:|---|
| **Bare-Protein Campaign (Waves 1–11)**<br>(`N624-B02` Stage 1 `v1–v4`, `histag_full`, `Wave 10 M2/v3` recovery) | `38` | `10,017` | `16,811` | **`~59.5 h`** | • `2026-11-20_N624_big`: `8,000` RFD4 BBs (`230 BB/h`, `~15.6 s/BB` with `W=4` workers) + `8,184` AF3 (`480` batch in `2,148–6,557 s`) + `7,627` Rosetta relax (`~10 s/struct` wall across 192 vCPUs) in **`36.2 h`** total wall time.<br>• `N624_v4_big`: `1,050` RFD4 BBs in `23,736 s` (`6.59 h`, **`22.6 s/BB`**); `900` AF3 `Sushi4` complexes in `3,190 s` (**`3.54 s/complex`** batched); `tmol` relax `250 s`; `ReGlyco` `149 s`.<br>• `N624_v2_sprint` (`2.36 h`), `N624_controls` (`2.62 h`), `N624_v2_soluble` (`0.65 h`), `N624_v4_rfd4raw` (`0.28 h`), `N624_histag_full` (`0.94 h`), `Wave 10 M2/v3` (`~9.8 h`). |
| **Glyco / Multivalent Campaign (Waves 12–16 + Fixed-Head Trimer + Wave 10–11 Glyco)** | `87` | `11,202` | `8,109` | **`~42.8 h`** | • Logged `timings.tsv` glyco runs: `20.87 h` (`Wave 3–9` AF3H/RFD4/ReGlyco/Chai-1; `Wave 10 DE-M1A` `4,390 s`, `Batch-1 Fusion v2` `4,342 s`, `Dual Evolved` `3,350 s`, `Final Full994 Panel` `5,624 s`, `Polish` `4,022 s`, `Freeze Val` `3,334 s`).<br>• `Wave 11` AF3H Phase 3 + Final Val: `11,233 s + 2,330 s = 3.77 h`.<br>• `Wave 12` (`finalists_full994_work`, `full994_templated`, `move2/3`): `~3.5 h`; **`11` `full994` AF3 (`1,120–1,296` tok)** took **`51.2–51.6 s` inference (`1280` bucket)** / **`75.9–101.2 s` (`1536` bucket)** + `15.4 s` featurise (`~67.5–117.7 s` total/complex).<br>• `Wave 16` prod (`2.06 h`) + `Wave 16b` 5-state (`6.42 h`); `Mini-Gal3 v2` pilot (`128` RFD4 BBs, `1.34 h` = `37.7 s/BB`) + `split_nc_w2` (`4.91 h`). |
| **Total `work` (`A100-SXM4-80GB`)** | **`125`** | **`21,219`** | **`24,920`** | **`~102.3 h`** | Equivalent to **`~118 DCU_ML`** (at `1.15×` A100-40GB baseline). |

---

### 1.3 Google Colab Fleet Compute (`[Measured]`)

#### A. Unified `wave15_multivalent_s4lock` Pool (`2026-11-30T02:44Z` – `2026-12-02T05:16Z UTC`)
- **Completed Jobs (`pool_queue/done/*.json`):** **`193` jobs** (`0` failed; `4` additional jobs actively running at snapshot: `3` AF3 + `1` MD; `17` pending).
- **Net Completed Job GPU-Hours:** **`71.45 h`** across all `193` finished jobs (note: `rfd4_colab_h3_v2_46_l2_1_sol01` had `assigned_gpu=null` in its queue JSON but verified `NVIDIA_L4_22GB` in its worker log, giving exact tier attribution):
  - **`L4 (22.5 GB)`**: `87` jobs (`82` AF3 + `5` RFD4) = **`37.35 h`** (`52.3%` of job hours)
  - **`A100 (40 GB)`**: `101` jobs (`97` AF3 + `3` RFD4 + `1` AF3H) = **`15.02 h`** (`21.0%`)
  - **`G4 (RTX PRO 6000 96 GB)`**: `4` jobs (`4` MD) = **`14.76 h`** (`20.7%`)
  - **`T4 (16 GB)`**: `1` job (`1` AF3H) = **`4.32 h`** (`6.0%`)
- **Gross Allocated VM-Hours (`pool_events.jsonl`):** **`113.66 VM-hours`** (`L4`: `60.20 h`, `A100`: `28.91 h`, `G4`: `24.38 h`, `T4`: `0.18 h`), plus `28.56 h` on the `4` currently live VMs (`w15-slot1` `G4` `11.26 h`, `w15-slot12` `A100` `8.71 h`, `w15-slot10` `L4` `4.44 h`, `w15-slot11` `L4` `4.15 h`). The gap between `71.45 h` finished-job time and gross VM time reflects active running jobs (`~10 h` so far), Drive cache warming (`~2–5 min`/VM), and `worker_session_lost` preemptions (`26` lost-slot events).

#### B. Measured Per-Job & Per-Input Colab Runtimes (`[Measured]`)

| Job Type & Sub-Bucket | Colab GPU | Jobs (`n`) | Total Inputs / Scale | Net Job Hours | Wall Time per Job (Mean / Median) | Unit Throughput / Rate (`[Measured]`) |
|---|---|---:|---|---:|---|---|
| **`af3_validate` Small** (`75–300` tok) | **`A100-40GB`** | `25` | `355` complexes | `1.95 h` | — | **`24.2 s/input`** median (`33.6 s` mean; range `14.1–130.0 s`) |
| **`af3_validate` Small** (`75–294` tok) | **`L4-24GB`** | `19` | `161` complexes | `2.30 h` | — | **`64.8 s/input`** median (`79.8 s` mean; **`2.68×` slower** vs A100 med) |
| **`af3_validate` Medium** (`350–765` tok) | **`A100-40GB`** | `46` | `280` complexes | `5.67 h` | — | **`74.3 s/input`** median (`77.9 s` mean; range `50.0–136.4 s`) |
| **`af3_validate` Medium** (`302–789` tok) | **`L4-24GB`** | `37` | `208` complexes | `11.18 h` | — | **`211.6 s/input`** median (`214.1 s` mean; **`2.85×` slower** vs A100 med) |
| **`af3_validate` Large** (`846–1,047` tok) | **`A100-40GB`** | `26` | `168` complexes | `5.93 h` | — | **`139.7 s/input`** median (`171.3 s` mean; range `89.1–347.0 s`) |
| **`af3_validate` Large** (`834–1,025` tok) | **`L4-24GB`** | `26` | `180` complexes | `17.14 h` | — | **`344.7 s/input`** median (`370.6 s` mean; **`2.47×` slower** vs A100 med) |
| **`af3_validate` All Pooled** | **`A100-40GB`** | `97` | `803` complexes | `13.54 h` | `8.38 m` / `6.73 m` | **`76.0 s/input`** median (`91.5 s` mean) |
| **`af3_validate` All Pooled** | **`L4-24GB`** | `82` | `549` complexes | `30.61 h` | `22.40 m` / `17.71 m` | **`216.8 s/input`** median (`232.6 s` mean; **`2.85×` slower** vs A100 med) |
| **`rfd4`** (`450` tok, `16` CIFs/job) | **`A100-40GB`** | `1` | `16` backbones | `0.25 h` | `14.88 m` | **`55.8 s/backbone`** (`0.93 min/BB`) |
| **`rfd4`** (`450` tok, `16` CIFs/job) | **`L4-24GB`** | `3` | `48` backbones | `2.33 h` | `46.6 m` / `46.2 m` | **`173.3 s/backbone`** (`2.89 min/BB`; **`3.10×` slower** vs A100) |
| **`rfd4`** (`750` tok, `16` CIFs/job) | **`A100-40GB`** | `2` | `32` backbones | `1.03 h` | `31.0 m` / `31.0 m` | **`116.2 s/backbone`** (`1.94 min/BB`) |
| **`rfd4`** (`750` tok, `16` CIFs/job) | **`L4-24GB`** | `2` | `32` backbones | `4.41 h` | `132.3 m` (86.9m, 177.7m) | **`326–666 s/backbone`** (**`2.80–5.73×` slower** vs A100) |
| **`af3h`** (`432` tok, `60–260` MCMC steps) | **`A100-40GB`** | `1` | `1` trajectory | `0.19 h` | **`11.63 m`** (`698 s`) | `1×` baseline |
| **`af3h`** (`432` tok, `60–260` MCMC steps) | **`T4-16GB`** | `1` | `1` trajectory | `4.32 h` | **`259.03 m`** (`15,542 s`) | **`22.3×` slower** than A100 |
| **`md` (`OpenMM 8.6.1 CUDA`)** (`~154.5k` atoms) | **`G4 (96 GB)`** | `2` | `2× 50 ns` | `7.94 h` | `175.4–300.7 m` | **`244.9–268.7 ns/day`** (`10.2–11.2 ns/hr`; `~4.5–5.0 h / 50 ns`) |
| **`md` (`OpenMM 8.6.1 CUDA`)** (`220–235k` atoms) | **`G4 (96 GB)`** | `2` | `50–100 ns` | `6.82 h` | `156.6–252.7 m` | **`209.7–218.0 ns/day`** (`8.7–9.1 ns/hr`) |
| **`md` (`OpenMM CUDA`)** (`~150k` atoms, W14) | **`L4 (22.5 GB)`** | `1` | `26.5 ns` run | `8.60 h` | `8.77 h` session | **`73.7 ns/day`** (`3.07 ns/hr`; **`3.3×` slower** than G4) |
| **`md` (`OpenMM CUDA`)** (`~150k` atoms, W13) | **`T4 (16 GB)`** | `1` | `10.2 ns` run | `8.79 h` | `9.15 h` session | **`27.6 ns/day`** (`1.15 ns/hr`; **`8.9×` slower** than G4) |

#### C. Colab Compute Units (CU) Burned (`[Measured]`)
- **Pre-top-up Wave 10 M2 Swarm (`w10-m2-w5`, `Nov 26–27`):** `400` RFD4 backbones across `s02..s05` (`904.94 CU` remaining on account pre-top-up).
- **Nov 29 Top-Up Baseline (`2,602.79 CU`) → `2026-12-02 13:16 CST` (`1,824.18 CU` remaining):** **`778.61 CU` total burned**:
  - `2026-11-29` Daytime + Wave 11/12 Colab runs (`track3_optiona` `0.74 h` A100, `track4b_l4` `0.94 h`, `track4_l4_2` `0.96 h`, `finalists_apo_hd` `0.36 h`, `wave11_af3h_smoke` `2.51 h`, `wave11_c1_comp1` `2.26 h`): `35.16 CU` (`8.74 CU` logged in `wave12_agent_kpi_2026-11-29.json` for Wave 12 screen).
  - `2026-11-29` Overnight (`Wave 13/14` `T4` `9.15 h` + `L4` `8.77 h` MD + `1AFB` AF3): `33.62 CU` (`2,567.63 → 2,534.01 CU`).
  - `2026-11-30` (`colab_cu_ledger.json`): **`175.50 CU`** (`2,534.01 → 2,358.51 CU`).
  - `2026-12-01` (`colab_cu_ledger.json`): **`291.06 CU`** (`2,358.51 → 2,067.45 CU`).
  - `2026-12-02` (`00:01–13:16 CST`, `colab_cu_ledger.json`): **`243.27 CU`** (`2,067.45 → 1,824.18 CU`, live rate `24.02 CU/hr` across `1× G4 + 1× A100 + 2× L4`).

---

## 2. Standardized Compute Unit (`1 DCU` = Design Compute Unit)

**Definition:** **`1.0 DCU` = `1.0` GPU-hour on an NVIDIA `A100-40GB` (`312` BF16 Tensor TFLOPS dense, `1,555–1,600 GB/s` HBM2, `40 GB` VRAM).**

Because modern structural biology pipelines contain two orthogonal hardware scaling regimes, **a single multiplier per card is physically wrong**:
1. **`DCU_ML` (AF3 / AF3H / RFD4-Proteina / MPNN):** Scales with **BF16/FP16 Tensor TFLOPS** (dominant in large Pairformer `N×N` attention and Diffusion transformers) blended with **VRAM Bandwidth (`GB/s`)** and **JAX/kernel launch latency** (dominant at small/medium `<=600` tokens). Requires `>= 32–48 GB` VRAM for intact full-length complexes (`1,400–1,800+` tokens).
2. **`DCU_MD` (Explicit-Solvent OpenMM PME MD, `100–235k` atoms):** Strictly **memory-bandwidth-bound (`GB/s`)** and single-precision (`FP32`/mixed-precision CUDA kernels) with low Tensor Core utilization and modest VRAM footprint (`< 4 GB`). Thus a `1,792 GB/s` GDDR7 card (`RTX 5090`, `209.5` BF16 TFLOPS) matches a `96 GB` workstation Blackwell (`G4`) in MD despite having `~4.8×` lower BF16 Tensor TFLOPS!

### Card Conversion Table (`Wall-Clock Hours = DCU / Relative_Throughput`)

| GPU Card | VRAM & Bus | Memory BW (`GB/s`) `[Spec-Sheet]` | Dense BF16/FP16 Tensor TFLOPS `[Spec-Sheet]` | `ML` Speed vs `A100-40GB` | **`1 DCU_ML` = Wall Hours** | `MD` Speed vs `A100-40GB` | **`1 DCU_MD` = Wall Hours** | Evidence Tag |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`A100-40GB` (Baseline)** | `40 GB` HBM2 | `1,555–1,600` | `312` | **`1.00×`** | **`1.00 h`** | **`1.00×`** | **`1.00 h`** | `[Measured]` ML / `[Benchmark-Estimated]` CUDA MD (`~185 ns/d`) |
| **`A100-80GB` (`work` SXM4)** | `80 GB` HBM2e | `2,039` | `312` | **`1.15×`** | **`0.87 h`** | **`1.20×`** | **`0.83 h`** | `[Measured]` ML (`~1.15×` bandwidth + `80GB`) / `[Benchmark-Estimated]` CUDA MD (`OpenCL` measured `84–114 ns/d`) |
| **`RTX PRO 6000 Blackwell` (`G4`)** | `96 GB` GDDR7 | `1,597–1,792` | `~1,000` | **`1.80×`** | **`0.56 h`** | **`1.38×`** | **`0.72 h`** | `[Measured]` MD (`245–269 ns/d @155k`) / `[Benchmark-Estimated]` ML (`AF3 v3.0.2+` CUDA `12.8+` req.) |
| **`H100-80GB` (PCIe / SXM)** | `80 GB` HBM3 | `2,000–3,350` | `756–989` | **`2.10×`** | **`0.48 h`** | **`1.50×`** | **`0.67 h`** | `[Benchmark-Estimated]` (2.4–3.2× BF16 TFLOPS; `~250–320 ns/d` MD) |
| **`RTX 5090` (`32 GB`)** | `32 GB` GDDR7 | `1,792` | `~209.5` *(FP32-acc cap)* | **`1.10×`** | **`0.91 h`** | **`1.45×`** | **`0.69 h`** | `[Benchmark-Estimated]` (GDDR7 BW beats A100-40; dense BF16 capped; `AF3 v3.0.2+` CUDA `12.8+` req.) |
| **`L40S` (`48 GB`)** | `48 GB` GDDR6 | `864` | `362` | **`1.05×`** | **`0.95 h`** | **`0.75×`** | **`1.33 h`** | `[Benchmark-Estimated]` (High BF16 TFLOPS for large AF3/RFD4; halved BW limits MD to `~135–145 ns/d`) |
| **`L40` (`48 GB`)** | `48 GB` GDDR6 | `864` | `~362` *(300W TDP)* | **`0.85×`** | **`1.18 h`** | **`0.70×`** | **`1.43 h`** | `[Benchmark-Estimated]` (Lower sustained clocks under 300W TDP vs L40S 350W) |
| **`RTX 4090` (`24 GB`)** | `24 GB` GDDR6X | `1,008` | `~330` | **`0.90×`** | **`1.11 h`** | **`0.90×`** | **`1.11 h`** | `[Benchmark-Estimated]` (`<=1,024` tok only; spills/OOMs `>1,200` tok AF3; `~165 ns/d` MD) |
| **`L4` (`24 GB`)** | `24 GB` GDDR6 | `300` | `121` | **`0.37×`** | **`2.70 h`** | **`0.40×`** | **`2.50 h`** | `[Measured]` (`1/2.47–2.85×` AF3, `1/3.10×` RFD4; `73.7 ns/d` MD vs G4 `255 ns/d`) |
| **`T4` (`16 GB`)** | `16 GB` GDDR6 | `320` | `65` *(FP16 only)* | **`0.10×`** | **`10.00 h`** | **`0.15×`** | **`6.67 h`** | `[Measured]` (`1/22.3×` AF3H; `27.6 ns/d` MD; OOM `>1,024` tok) |

---

## 3. Master Performance & Rate-Limiting Factor Matrix (Per Task × Per Card)

Unit jobs standardized below:
- **RFD4 / RFdiffusion:** `16` backbones @ `450–750` tokens (`~100–140 aa` binder + target context).
- **MPNN (`SolubleMPNN` / `LigandMPNN`):** `100` sequences across `16` backbones.
- **AF3 Validation (Med):** `10` complexes @ `400–800` tokens (`1` seed, `5` diffusion samples).
- **AF3 Large Complex:** `10` full-length complexes @ `1,400–1,800` tokens (`994-aa` Factor C + glycan + fusion).
- **AF3H Hallucination:** `1` dual-state MCMC trajectory (`60–120` steps, `~430` tokens).
- **OpenMM Explicit MD:** `50 ns` production @ `~100–150k` atoms (`2–3 fs` timestep HMR, `OPC`/`TIP3P` + `AMBER/GLYCAM06j`).
- **CPU MSA / Relax / Scoring:** `100` structures (`mmseqs2`/jackhmmer DB lookup + Rosetta/tmol FastRelax + ReGlyco + geometric filters).

### 3.1 GPU Tasks × Card Matrix (Speed Multiplier vs `A100-40GB = 1.00×`, Est. Wall-Clock, VRAM Fit, Rate-Limiting Factor)

| Task (Unit Job) | `A100-40GB` (Base `1.00×`) | `A100-80GB` (`work`) | `G4` (`RTX PRO 6000 96GB`) | `H100-80GB` | `RTX 5090` (`32GB`) | `L40S` (`48GB`) | `L40` (`48GB`) | `RTX 4090` (`24GB`) | `L4` (`24GB`) | `T4` (`16GB`) |
|---|---|---|---|---|---|---|---|---|---|---|
| **1. RFD4 / RFdiffusion**<br>(`16` BBs @ `450–750` tok) | **`1.00×`**<br>`15–31 m` `[M]`<br>`PASS`<br>*Limit:* BF16 Tensor + diffusion step latency | **`1.10×`**<br>`6–20 m` `[M]`<br>`PASS`<br>*Limit:* BF16 Tensor (`312` TF) + Python/AtomWorks I/O | **`1.85×`**<br>`8–17 m` `[E]`<br>`PASS`<br>*Limit:* `cuEquivariance` kernel dispatch & step count | **`2.10×`**<br>`7–15 m` `[E]`<br>`PASS`<br>*Limit:* Kernel launch overhead across 100–200 ODE steps | **`1.20×`**<br>`13–26 m` `[E]`<br>`PASS`<br>*Limit:* `209.5` TF dense BF16 cap vs `1,792 GB/s` BW | **`1.15×`**<br>`13–27 m` `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` GDDR6 BW vs `362` BF16 TF | **`0.95×`**<br>`16–33 m` `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` BW + `300W` TDP throttling | **`0.95×`**<br>`16–33 m` `[E]`<br>`PASS`<br>*Limit:* `24 GB` batch-size cap + `1,008 GB/s` BW | **`0.33×`**<br>`46–132 m` `[M]`<br>`PASS` (`<=850` tok)<br>*Limit:* `121` TF + `300 GB/s` BW (`3.1×` slower) | **`0.12×`**<br>`125–260 m` `[E]`<br>`Spill/OOM` (`>600` tok)<br>*Limit:* No BF16 (`65` TF FP16) + `16 GB` VRAM |
| **2. Soluble / LigandMPNN**<br>(`100` seqs) | **`1.00×`**<br>`~45 s` `[E]`<br>`PASS`<br>*Limit:* Disk PDB parse & CPU I/O | **`1.05×`**<br>`~40 s` `[M]`<br>`PASS`<br>*Limit:* CPU PDB featurisation (`<2 GB` VRAM) | **`1.40×`**<br>`~32 s` `[E]`<br>`PASS`<br>*Limit:* Single-thread Python PDB I/O | **`1.45×`**<br>`~30 s` `[E]`<br>`PASS`<br>*Limit:* CPU/disk I/O (GPU idle `>70%`) | **`1.30×`**<br>`~35 s` `[E]`<br>`PASS`<br>*Limit:* Host-to-device transfer & Python loop | **`1.10×`**<br>`~40 s` `[E]`<br>`PASS`<br>*Limit:* Host CPU I/O | **`1.00×`**<br>`~45 s` `[E]`<br>`PASS`<br>*Limit:* Host CPU I/O | **`1.15×`**<br>`~39 s` `[E]`<br>`PASS`<br>*Limit:* Host CPU I/O | **`0.65×`**<br>`~70 s` `[E]`<br>`PASS`<br>*Limit:* PCIe transfer + `300 GB/s` BW | **`0.40×`**<br>`~110 s` `[E]`<br>`PASS`<br>*Limit:* Turing SM count & PyTorch overhead |
| **3. AF3 Validation (Med)**<br>(`10` cplx, `400–800` tok) | **`1.00×`**<br>`12.4 m` (`74.3s/in`) `[M]`<br>`PASS`<br>*Limit:* JAX XLA compile + HBM BW (`1,555 GB/s`) | **`1.15×`**<br>`~10.8 m` `[M]`<br>`PASS`<br>*Limit:* JAX compile + featurise (`~15s/in` CPU) | **`1.75×`**<br>`~7.1 m` `[E]`<br>`PASS` *(v3.0.2+)*<br>*Limit:* JAX/Tokamax compile & CPU featurise | **`2.05×`**<br>`~6.0 m` `[E]`<br>`PASS`<br>*Limit:* CPU featurise + kernel launch latency | **`1.15×`**<br>`~10.8 m` `[E]`<br>`PASS` *(v3.0.2+)*<br>*Limit:* `209.5` TF BF16 dense cap (`1,792 GB/s` helps diffusion) | **`1.05×`**<br>`~11.8 m` `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` BW during diffusion/layernorm | **`0.85×`**<br>`~14.6 m` `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` BW + `300W` clocks | **`0.90×`**<br>`~13.8 m` `[E]`<br>`PASS` (`<=800` tok)<br>*Limit:* `1,008 GB/s` BW + `24 GB` bucket cap | **`0.35×`**<br>`35.3 m` (`211.6s/in`) `[M]`<br>`PASS` (`mem_frac=3.2`)<br>*Limit:* `121` TF + `300 GB/s` + unified-mem spill | **`0.12×`**<br>`~100 m` `[E]`<br>`Spill/OOM >768`<br>*Limit:* `16 GB` VRAM + no BF16 (`65` TF) |
| **4. AF3 Large Complex**<br>(`10` cplx, `1,400–1,800` tok) | **`1.00×`**<br>`~28 m` (`~170s/in`) `[E]`<br>`PASS` (`<=1,536`) / `Spill >1,700`<br>*Limit:* `O(N²)` Pairformer activations & `40 GB` ceiling | **`1.20×`**<br>`~11–20 m` (`68–118s/in @1280-1536`) `[M]`<br>`PASS`<br>*Limit:* `O(N²)` Evoformer/Pairformer BF16 compute (`312` TF) | **`1.95×`**<br>`~14 m` `[E]`<br>`PASS` *(v3.0.2+, 96GB)*<br>*Limit:* `1,000` TF BF16 + `96 GB` fits `2,048+` cleanly | **`2.30×`**<br>`~12 m` `[E]`<br>`PASS` (`80 GB`)<br>*Limit:* `756–989` TF BF16 + `2.0–3.35 TB/s` HBM3 | **`1.00×`**<br>`~28 m` `[E]`<br>`PASS <=1,536` / **`Spill >1,650`**<br>*Limit:* `32 GB` VRAM ceiling at `2,048` bucket + `209.5` TF BF16 | **`1.15×`**<br>`~24 m` `[E]`<br>`PASS` (`48 GB`)<br>*Limit:* `864 GB/s` GDDR6 BW on `O(N²)` pair tensors | **`0.90×`**<br>`~31 m` `[E]`<br>`PASS` (`48 GB`)<br>*Limit:* `864 GB/s` BW + `300W` TDP | **`0.50×`**<br>`~56+ m` `[E]`<br>**`Spill / OOM`** (`24 GB`)<br>*Limit:* **`24 GB` VRAM overflow** -> PCIe thrash/OOM | **`0.30×`**<br>`58+ m` (`345s/in @1k`) `[M]`<br>**`Spill / OOM`** (`22.5 GB`)<br>*Limit:* **`22.5 GB` VRAM OOM** (`>1,400` tok) + `300 GB/s` | **`0.00×`**<br>`N/A`<br>**`OOM`** (`16 GB`)<br>*Limit:* **Hard OOM `>1,024` tok** (`pool_manager` blocked) |
| **5. AF3H Hallucination**<br>(`1` traj, `60–120` MCMC steps) | **`1.00×`**<br>`11.6 m` (`60–260` stp) `[M]`<br>`PASS`<br>*Limit:* Sequential AF3 trunk evals (`no batching`) | **`1.15×`**<br>`9.5–13.9 m` (`60` stp, `2` states) `[M]`<br>`PASS`<br>*Limit:* Non-parallel MCMC step loop + ligand/mpnn calls | **`1.80×`**<br>`~6.5 m` `[E]`<br>`PASS` *(v3.0.2+)*<br>*Limit:* Per-step JAX dispatch & Python scoring | **`2.10×`**<br>`~5.5 m` `[E]`<br>`PASS`<br>*Limit:* Sequential step latency | **`1.10×`**<br>`~10.5 m` `[E]`<br>`PASS` *(v3.0.2+)*<br>*Limit:* `209.5` TF BF16 dense cap per trunk pass | **`1.05×`**<br>`~11.0 m` `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` pairformer BW | **`0.85×`**<br>`~13.6 m` `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` + `300W` TDP | **`0.90×`**<br>`~12.9 m` `[E]`<br>`PASS` (`<=800` tok)<br>*Limit:* `24 GB` multi-state graph retention | **`0.35×`**<br>`~33 m` `[E]`<br>`PASS` (`<=700` tok)<br>*Limit:* `121` TF + `300 GB/s` BW | **`0.045×`**<br>`259.0 m` `[M]`<br>`PASS` (`432` tok)<br>*Limit:* **No BF16** + `65` TF (`22.3×` slower!) |
| **6. OpenMM Explicit MD**<br>(`50 ns`, `~100–150k` atoms) | **`1.00×`**<br>`~6.5 h` (`~185 ns/d`) `[E]`<br>`PASS` (`<4 GB`)<br>*Limit:* HBM2 BW (`1,555 GB/s`) + PME FFT latency | **`1.20×`**<br>`~5.4 h` (`~220 ns/d` CUDA) `[E]` *(OpenCL `101–114 ns/d` `[M]`)*<br>`PASS`<br>*Limit:* HBM2e BW (`2,039 GB/s`) + PCIe/driver | **`1.38×`**<br>`4.5–4.9 h` (`245–269 ns/d`) `[M]`<br>`PASS`<br>*Limit:* GDDR7 BW (`~1.7 TB/s`) + PME nonbonded latency | **`1.50×`**<br>`~4.3 h` (`~280 ns/d`) `[E]`<br>`PASS`<br>*Limit:* HBM3 BW (`2.0–3.35 TB/s`) + kernel launch | **`1.45×`**<br>`~4.4 h` (`~270 ns/d`) `[E]`<br>`PASS`<br>*Limit:* **`1,792 GB/s` GDDR7 BW** (dominates $/ns!) | **`0.75×`**<br>`~8.6 h` (`~140 ns/d`) `[E]`<br>`PASS`<br>*Limit:* **`864 GB/s` GDDR6 BW** (half of 5090/A100!) | **`0.70×`**<br>`~9.3 h` (`~130 ns/d`) `[E]`<br>`PASS`<br>*Limit:* `864 GB/s` GDDR6 BW + `300W` TDP | **`0.90×`**<br>`~7.2 h` (`~165 ns/d`) `[E]`<br>`PASS`<br>*Limit:* `1,008 GB/s` GDDR6X BW | **`0.40×`**<br>`16.3 h` (`73.7 ns/d`) `[M]`<br>`PASS`<br>*Limit:* **`300 GB/s` BW** (`3.3×` slower than G4) | **`0.15×`**<br>`43.5 h` (`27.6 ns/d`) `[M]`<br>`PASS`<br>*Limit:* **`320 GB/s` BW** + old Turing FP32 (`8.9×` slower) |

*Note:* `[M]` = `[Measured]`, `[E]` = `[Benchmark-Estimated]`. `11 GB` vGPU L40 slices are **OOM** on Tasks 1, 3, 4, and 5 (`>12–16 GB` peak activations).

### 3.2 CPU / I/O Bottlenecks (`Task 7: CPU MSA / Rosetta Relax / ReGlyco / Trajectory Analysis`)

| Sub-Task | `work` (`2× Xeon 8558P`, `96c / 192 vCPU`, `1 TiB` RAM, RAID) `[Measured]` | Cloud CPU Node (`32–64` physical cores, local NVMe SSD) `[Benchmark-Estimated]` | Cloud Bottleneck Warning |
|---|---|---|---|
| **AF3 Genetic MSA Search (`--run_data_pipeline=true`, `627 GB` DBs)** | `~4–8 min` per unique protein chain (amortized once per target/scaffold; `15.4 s` featurise when MSA cached) `[Measured]` | `~6–12 min` on `32–64c` with local NVMe (`>=3 GB/s` read) | **Network-attached HDD/NFS (`<500 MB/s`) stalls AF3 CPU data pipeline by `5–10×` (`30–60 min/MSA`)** — always pin `627 GB` DBs on local NVMe and share precomputed `*_data.json` MSAs! |
| **Rosetta Relax (`100` structures)** | `~16.5 min` (`~4,750 s` per `480` structs in `N624_big`) `[Measured]` | `~30–55 min` (`32–64` cores) | Linearly scales with physical CPU cores & RAM bandwidth (needs `~2–4 GB` RAM/worker). |
| **`tmol 0.2.0` / OpenMM Glycan Relax (`100` structures)** | `~2–9 min` GPU (`~5.4 s/glyco-complex` OpenMM; `~1.5 s/prot` `tmol`) `[Measured]` | `~2–9 min` on any `>=16 GB` GPU | `tmol 0.2.0` lacks sugar CCDs — glycan relaxation requires OpenMM `AMBER+GLYCAM06j`. |
| **`ReGlyco 0.2.3` Glycan Clash Ensemble (`100` complexes × `4` glycans)** | `~5–8 min` (`4.6 s` per complex×glycan×seed @ 4t × 8 parallel) `[Measured]` | `~10–15 min` (`32–64` cores) | Purely CPU-thread & local cache bound (`--offline` GlyTouCan cache). |

---

## 4. End-to-End Project Pipeline Compute Budget (Stage-by-Stage in `DCU` + Per-Card Hours)

All `DCU` values below are derived from our `[Measured]` `work` (`A100-80GB`) and Colab (`A100-40GB`, `L4`, `G4`) stage timings, standardized to **`1 DCU_ML` = `1.0 h` on `A100-40GB`** and **`1 DCU_MD` = `1.0 h` on `A100-40GB`**.

### 4.1 Pipeline A — Bare-Protein *De Novo* Binder Campaign (e.g., `N624-B02` Stage 1)

| Stage | Workload Scope | `DCU_ML` | `DCU_MD` | Notes / `[Measured]` Basis |
|---|---|---:|---:|---|
| **1. Target Prep & Baseline** | Intact-SASA hotspots, target AF3/MSA caching | `0.2` | `0.0` | `0.1–0.3 h` `[Measured]` |
| **2. Backbone Generation (`RFD4`)** | `1,500` backbones (`~60–100 aa` + `215 aa` target arm) | `11.0` | `0.0` | `22.6 s/BB` on `A100-80GB` (`v4_big`) → `~26.4 s/BB` on `A100-40GB` |
| **3. Sequence Design (`SolubleMPNN`)** | `300` survivor BBs × `8` seqs = `2,400` seqs + pre-filters | `0.5` | `0.0` | `434 s` for `2,050` seqs in `v4_big` (`CPU` filters run concurrently) |
| **4. AF3 Apo/Holo Screening** | `~1,200` cropped complexes (`~160–350` tok) + `300` monomers | `10.0` | `0.0` | `~24.2 s/input` med small AF3 on `A100-40GB` (`355` inputs `[M]`) |
| **5. Intact Full-Length + Tag Val** | `~120` intact complexes (`1,000–1,400` tok) incl. `His6` & `-ctl` | `4.0` | `0.0` | `~120 s/input` (`1,000–1,400` tok on `A100-40GB`) |
| **6. Explicit-Solvent MD (`5× 50 ns`)** | `5` finalists × `50 ns` (`~120–150k` atoms) | `0.0` | `32.5` | `~6.5 h` per `50 ns` on `A100-40GB` (`~185 ns/day` benchmarked) |
| **Pipeline A Total** | **Full Campaign (Design → `5× 50 ns` MD)** | **`25.7`** | **`32.5`** | **Total = `58.2 DCU`** |

**Pipeline A Wall-Clock Hours (`1×` GPU / `4×` GPUs):**

| Card | `ML` Hours (`25.7 DCU_ML`) | `MD` Hours (`32.5 DCU_MD`) | Total `1× GPU` Hours | Total `4× GPUs` Hours | Large-Complex / Operational Caveat |
|---|---:|---:|---:|---:|---|
| **`RTX 5090 (32 GB)`** | `23.4 h` | `22.4 h` | **`45.8 h`** | **`11.4 h`** | Requires `AF3 v3.0.2+` + CUDA `12.8+`; `32 GB` fits `<=1,536` tok natively |
| **`RTX 4090 (24 GB)`** | `28.6 h` | `36.1 h` | **`64.7 h`** | **`16.2 h`** | Stage 5 (`>1,200` tok) risks unified-mem spill / OOM on `24 GB` |
| **`L40S (48 GB)`** | `24.5 h` | `43.3 h` | **`67.8 h`** | **`17.0 h`** | Zero VRAM spill up to `2,048` tok; `864 GB/s` slows MD (`~1.9×` vs 5090) |
| **`L40 (48 GB)`** | `30.2 h` | `46.4 h` | **`76.7 h`** | **`19.2 h`** | Zero VRAM spill; slower `300W` TDP clocks |
| **`A100-40GB` (Baseline)** | `25.7 h` | `32.5 h` | **`58.2 h`** | **`14.6 h`** | Clean native fit for all Stage 1–6 tasks |
| **`L4 (24 GB)`** | `69.5 h` | `81.3 h` | **`150.7 h`** | **`37.7 h`** | Stage 5 (`>1,200` tok) triggers unified-mem `3.2` thrashing or OOM |

---

### 4.2 Pipeline B — Multivalent / Glycoform-Specific Binder Campaign (e.g., `N624-G01`)

| Stage | Workload Scope | `DCU_ML` | `DCU_MD` | Notes / `[Measured]` Basis |
|---|---|---:|---:|---|
| **1. Heads + Rigid Elbows / CP (`RFD4`)** | `1,000` backbones (`~450–750` tok fixed-head/trimer context) | `32.0` | `0.0` | `1.94 min/BB` (`750` tok) & `0.93 min/BB` (`450` tok) on `A100-40GB` `[M]` |
| **2. `SolubleMPNN` / `LigandMPNN` + HBNet/tmol** | `~3,000` hybrid pocket+surface seqs + Rosetta HBNet + relax | `1.5` | `0.0` | `LigandMPNN` pocket (`<=10 Å`) + `SolubleMPNN` surface + `tmol` |
| **3. Decoupled `Stage 1A` + `Stage 1B` AF3** | `Stage 1A` (`600` Apo `1×`/`3×` inputs, `~45s`) + `Stage 1B` (`500` Holo `3×`+bare, `~75s`) | `18.0` | `0.0` | `74.3 s/input` med (`301–800` tok) on `A100-40GB` `[M]` |
| **4. `Stage 2` Multi-Seed Holo + Counter-Screens** | `400` large complexes (`A3G3F`, `A3G0F`, `A3G1F`, `A4G2F`, `full994`, `3` seeds) | `16.0` | `0.0` | `139.7 s/input` med (`846–1,047` tok) `[M]` to `~170 s` (`1,400–1,600` tok) |
| **5. Targeted `AF3H` Refinement (Optional)** | `12` dual-state trajectories × `~60–120` MCMC steps | `4.5` | `0.0` | `11.6 min` per traj (`432` tok) on `A100-40GB` `[M]` (scaled for `~550` tok) |
| **6. Explicit-Solvent MD (`10× 50 ns`)** | `10` trajectories × `50 ns` (`~200–235k` atoms trimer+glycan) | `0.0` | `80.0` | `~150 ns/day` (`8.0 h / 50 ns`) on `A100-40GB` (`220–235k` atoms scaled from `G4` `210–218 ns/day` `[M]`) |
| **Pipeline B Total** | **Full Campaign (Heads → `10× 50 ns` MD)** | **`72.0`** | **`80.0`** | **Total = `152.0 DCU`** |

**Pipeline B Wall-Clock Hours (`1×` GPU / `4×` GPUs):**

| Card | `ML` Hours (`72.0 DCU_ML`) | `MD` Hours (`80.0 DCU_MD`) | Total `1× GPU` Hours | Total `4× GPUs` Hours | Large-Complex / Operational Caveat |
|---|---:|---:|---:|---:|---|
| **`RTX 5090 (32 GB)`** | `65.5 h` | `55.2 h` | **`120.6 h`** | **`30.2 h`** | Fastest overall wall-clock (`1,792 GB/s` crushes `80 DCU_MD`); offload `>1,650` tok to burst `80/96 GB` |
| **`RTX 4090 (24 GB)`** | `80.0 h` | `88.9 h` | **`168.9 h`** | **`42.2 h`** | **Blocks Stage 4 `>1,200` tok (`OOM/spill`)** — requires `>=48 GB` node for Stage 4 |
| **`L40S (48 GB)`** | `68.6 h` | `106.7 h` | **`175.2 h`** | **`43.8 h`** | `48 GB` runs all Stage 4 complexes natively (`0` OOM); MD is `1.93×` slower than 5090 |
| **`L40 (48 GB)`** | `84.7 h` | `114.3 h` | **`199.0 h`** | **`49.7 h`** | `48 GB` native fit; slowest MD among `48 GB` cards |
| **`A100-40GB` (Baseline)** | `72.0 h` | `80.0 h` | **`152.0 h`** | **`38.0 h`** | Native fit up to `1,536` tok; tight on `1,800–2,048` tok |
| **`L4 (24 GB)`** | `194.6 h` | `200.0 h` | **`394.6 h`** | **`98.6 h`** | **OOM / severe thrash on Stage 4 `>1,200` tok**; `2.85×` slower AF3 & `3.3×` slower MD |

---

## 5. Actionable Cloud Fleet Recommendation for This Afternoon's Proposal

To support concurrent Bare-Protein (`~58 DCU`) and Multivalent/Glyco (`~152 DCU`) waves with `< 24–36 h` turnaround per wave and zero VRAM bottlenecks:

### 5.1 Recommended Tier Mix

1. **Primary Workhorse Pool (Pick Option A or B based on cloud pricing & software stack readiness):**
   - **Option A (Best Performance / Dollar — Recommended if `AF3 v3.0.2+` + CUDA `12.8+` is deployed):** **`2–4× RTX 5090 (32 GB GDDR7)`**.
     - **Why:** Delivers the fastest explicit-solvent MD (`~270 ns/day`, `1,792 GB/s` GDDR7) — cutting the dominant `MD` half of our workload by **`~1.9×` vs `L40S`** — while running `RFD4`, `MPNN`, `AF3H`, and `AF3` (`<= 1,536` tokens) natively in `32 GB`.
     - **Mandatory SW Guardrail:** Must run **`AlphaFold v3.0.2+` + CUDA `12.8+` + Tokamax** (`AF3 v3.0.1` / JAX `0.4.34` fails `sm_120` compilation, as observed on Colab `G4`).
   - **Option B (Drop-In `AF3 v3.0.1` Stability & Maximum Headroom):** **`2–4× L40S (48 GB)`**.
     - **Why:** `48 GB ECC` fits full-length `1,400–1,800` token complexes natively with zero unified-memory spill and runs `sm_89` CUDA `12.6` (`AF3 v3.0.1`) out of the box, at the cost of `~1.9×` longer MD wall time (`864 GB/s`).
2. **On-Demand Burst Node (`1× A100-80GB` or `1× RTX PRO 6000 Blackwell [G4 96 GB]`):**
   - **Why:** Reserved strictly on-demand (not 24/7) for giant intact-enzyme + trimer complexes (`1,650–2,048+` tokens, e.g., `full994_dual` + fusion) that exceed `32 GB` on `RTX 5090`, plus long `100 ns` confirmatory MD trajectories (`210–269 ns/day` measured on `G4`).
3. **Dedicated CPU / High-IOPS Storage Node (`32–64` physical cores, `128–256 GB` RAM, `>= 2 TB` local NVMe SSD):**
   - **Why:** Keeps the `627 GB` AF3 genetic databases on local NVMe (`>= 3 GB/s`), runs `mmseqs2`/jackhmmer MSAs once per target, executes parallel Rosetta relax / `ReGlyco 0.2.3` (`4.6 s` per state), and prevents CPU/disk I/O from leaving expensive GPUs idle.

### 5.2 Hardware Tiers Explicitly Rejected (With Empirical Reasons)

- **REJECT `11 GB` vGPU `L40` Slices:** Unusable for structural design. Both `AF3` (`>500` tok) and `RFD4-Proteina` (`450–750` tok) exceed `11 GB` peak VRAM, causing immediate `CUDA_ERROR_OUT_OF_MEMORY` or catastrophic PCIe unified-memory thrashing.
- **REJECT `H100` on Colab (`~18 CU/hr`):** Burns **`~1.8–2.7×` more CU/hr** than `G4` (`~6.7–10 CU/hr`) or `A100-40GB` (`~7–13 CU/hr`), suffers chronic `pool_shortage`, and offers negligible MD speedup over `G4` (`RTX PRO 6000 Blackwell` measured at `245–269 ns/day`).
- **REJECT `T4 (16 GB)`:** Hard `OOM` above `1,024` tokens, lacks native `BF16`, runs `AF3H` **`22.3×` slower** than `A100` (`259.0 min` vs `11.6 min` `[Measured]`), and runs explicit MD **`8.9×` slower** than `G4` (`27.6 ns/day` vs `245–269 ns/day` `[Measured]`).
