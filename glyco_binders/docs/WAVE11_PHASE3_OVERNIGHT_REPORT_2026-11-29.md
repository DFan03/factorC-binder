# Wave 11 Phase 3 Overnight Report (`2026-11-29`, `N624-G01`)

**Date:** `2026-11-29` (`UTC`) | **Campaign:** `N624-G01` (Factor C `P28175`) | **Verdict:** **`ROUND_FAILED` (`0/4` GO on intact `full994`)**
**Source Artifacts:** [wave11_phase3_final_val.tsv](file://<HOME>/protein-design/glyco_binders/results/wave11_phase3_final_val/wave11_phase3_final_val.tsv) | [wave11_phase3_final_val.json](file://<HOME>/protein-design/glyco_binders/results/wave11_phase3_final_val/wave11_phase3_final_val.json) | [argon_phase3_final_audit.json](file://<HOME>/protein-design/glyco_binders/results/wave11_phase3_final_val/logs/argon_phase3_final_audit.json)

---

**Wave 11 Phase 3 (`11,233 s` search + `2,330.2 s` final validation) produced `0/4` intact `full994` GO passers (`ROUND_FAILED`, handed to `Platinum` / morning user decision), while achieving a strong inner-loop `Sushi4+N624` breakthrough on *de novo* `0/0/0` `T3_seed4_cath34050_step10` (`10/16` GO checks: `g_ip = 0.670`, `ipsae_g(d4) = 0.480` [min `0.3635`], `bare = 0.174`, `apo pLDDT = 92.37`, `apo RMSD = 0.887 A`, `homodimer PASS 0.000 / 0.180`, `4/5` `fb=0`, `tmol 5/5 c22=0`), clean `T4_blank_125aa` negative-control rejection (`0.0433 < 0.20`), intact `7` Wave 10 Batch-1 leads, `51`-row synced `binder-design-playbook` (`6714a75`), and untouched `904.94 CU` Colab balance (`work` GPU free at `972/81,920 MiB`).**

---

## 1. Overnight Execution & Wall Time (`UTC`)

- **Phase 3 `v2` Constrained `AF3H` (`T1..T4`):** `11,233 s` (`3.12 hr`, completed `2026-11-28T23:19Z`), yielding `4` `fb=0` *de novo* `0 Cys / 0 Pro / 0 sequon` leads (`T1_step53`, `T2_step7`, `T3_step5`, `T3_step10`) and rejecting `T4_blank_125aa` at step `30` (`EARLY_KILLED_STEP_30`, `best_min2 = 0.0433 < 0.20`).
- **Final 16-Check Validation Suite:** `2,330.2 s` (`38.8 min`, completed `2026-11-29T00:02:47Z`) across `5` unseen `Sushi4/bare/apo` seeds, `2`-seed `apo 2x homodimer`, `tmol 0.2.0 beta2016_cart`, and intact `full994_{n624,bare,n523_only,dual}`.

---

## 2. Quantitative 4-Candidate Summary (`wave11_phase3_final_val.tsv`)

| `cand_id` (`len`, `hyg`) | `checks` | `s4` `g_ip` / `ipsae_d4` (`min`) | `f_bur` / `ch_pi` / `fb=0` | `apo` `pLDDT` / `RMSD` | `homodimer` (`ipSAE/ipTM`) | `tmol` (`ok/stereo/c22`) | `full994` (`n624_g_ip/c45/prot/ctld/c22`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`T3_seed4_cath34050_step10`** (`126`, `0/0/0`) | **`10/16`** | **`0.6700`** / **`0.4798`** (`0.3635`) | `0.4758` / `0.0` / `4/5` | **`92.37`** / **`0.887 A`** | **`0.0000` / `0.180`** | `5/5` / `0/5` / **`0`** | `0.0267` / `0.0` / `69.3` / `56` / `1` |
| `T3_seed4_cath34050_step5` (`126`, `0/0/0`) | `8/16` | `0.4673` / `0.1546` (`0.0`) | `0.5784` / `0.0` / `5/5` | `93.17` / `0.824 A` | `0.0000` / `0.140` | `5/5` / `4/5` / `0` | `0.0300` / `0.3` / `85.3` / `100` / `6` |
| `T1_v2_rescued_step53` (`140`, `0/0/0`) | `5/16` | `0.5907` / `0.2439` (`0.0`) | `0.6560` / `0.0` / `5/5` | `84.62` / `2.104 A` | `0.0216` / `0.520` | `0/5` / `0/5` / `999` | `0.0200` / `0.0` / `43.0` / `0` / `2` |
| `T2_seed2_cath26040_step7` (`125`, `0/0/0`) | `5/16` | `0.4460` / `0.1562` (`0.0`) | `0.5725` / `0.0` / `3/5` | `92.07` / `3.851 A` | `0.0147` / `0.350` | `2/5` / `1/5` / `999` | `0.0200` / `0.0` / `45.0` / `0` / `1` |

- **Control Calibration:** `T4_blank_125aa` cleanly failed (`best_min2 = 0.0433 < 0.20`), confirming that context-born `Sushi4+N624` gains (`T3_step10` `0.670`, `T1_step53` `0.591`) are not diffusion/scoring hallucinations.

---

## 3. Root Causes of `0/4` GO (`Argon` Audit) & Asset Status

1. **Intact `full994` Collapse (`0/4` `n624_c45 >= 20`, `f994_g_ip = 0.020–0.030`):** Despite `4/5` unseen `Sushi4` seeds of `T3_step10` clearing the CPU `full_bare` shell (`fb = 0`), every candidate lost `N624` glycan contact on intact `994-aa` Factor C (`0.0–0.3` glycan contacts vs `43.0–85.3` protein contacts and `0–100` CTLD contacts). As shown in the `v2` benchmark, monomeric `Sushi4` glycan scores below the `s4 >= 0.75–0.85` lock-on cliff do not hold standalone `full994_n624` without an `M2` anchor.
2. **`ch_pi = 0.0` Across All `4` Leads:** Candidates docked primarily onto glycan chains `D/F/K` rather than the scoped `H/K/N` core/branch window, and all four sequences contained `0` Trp residues.
3. **`tmol_strict_stereo` Flip Sensitivity:** `T3_step10` and `T3_step5` both achieved `5/5` clash-free `tmol` relaxation (`tmol_clash22_max = 0`), whereas `tmol_strict_stereo` failed `0/5` on `T3_step10` (and `5/5` / `4/5` on `T1`/`T2`/`T3_step5`) due to pre-existing raw AF3 `C1` chiral flips across `F/L/N` residues (`L:1` vs `N:1` identity error on `T1`/`T2`).
4. **Preserved Assets & Next Step:**
   - **Wave 10 Batch-1 Freeze Intact:** All `7` tagless intact `N624-G01` champions remain frozen in [wave10_g01_batch1_2026-11-28](file://<HOME>/protein-design/glyco_binders/results/ready_to_test/wave10_g01_batch1_2026-11-28/manifest.tsv) (`N624-B02` untouched).
   - **Global Playbook & Compute:** `51`-row [SKILL.md](file://<HOME>/.gemini/skills/binder-design-playbook/SKILL.md) / `incident_ledger.md` synced (`6714a75`); `work` GPU free (`972/81,920 MiB`); Colab `904.94 CU` untouched.
   - **Decision for Morning (`Platinum` + User):** Either (a) fuse `T3_step10` (`0/0/0`, `apo 92.4`, `homodimer 0.180`, `Sushi4 g_ip=0.670`) directly to detuned `M2` (`099_R2`/`052_R2`) via Tier-1 domain insertion / linear fusion to test whether cis-avidity rescues intact `full994`, or (b) run `Platinum`-calibrated `AF3H` with `D/F/K` + Trp CH–π targeting (`904.94 CU` Colab).
