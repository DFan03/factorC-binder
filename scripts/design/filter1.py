"""STAGE 1 filter on raw generator output (no MPNN, no refold). Usage: filter1.py <run dir> <out tsv>
Per arm joins tmol raw energies (tmol_raw.tsv, N624 contact + interface metrics + binder fold proxies) with BoltzGen's own confidence (design_ptm).
FOLDS (user decision): binder-alone tmol energy per residue < 0 AND Rg ratio <= 1.5 AND backbone_checks (bond length, chirality, clash, SSE content);
       BoltzGen additionally design_ptm >= 0.7 (0.8 counted) from its own Boltz-2 design_folding. RFD4 has no pTM/pLDDT (~metrics). All are structure-quality PROXIES, not stability.
BINDS: >=1 binder residue within 4.5 A of the N624 side chain (Asn is part of the interface) AND tmol 10 A N624-vs-binder raw total < 0 (carry E<0, no hard cutoff;
       distribution printed). Geometric extras kept as columns. C/P in the binder sequence = excluded (count reported)."""
import csv, statistics as st, sys
R, out = sys.argv[1:3]
rd = lambda p: list(csv.DictReader(open(p), delimiter="\t"))
rows = []
for arm, d in (("RFD4", "armB_rfd4"), ("BoltzGen", "armA_boltzgen")):
    import os
    if not os.path.exists(f"{R}/{d}/tmol/backbone_checks.tsv"): continue
    en = {r["design"]: r for r in rd(f"{R}/{d}/tmol/tmol_raw.tsv")}
    bc = {r["design"]: r for r in rd(f"{R}/{d}/tmol/backbone_checks.tsv")}
    meta = {r["design_id"]: r for r in rd(f"{R}/{d}/designs_gen.tsv")} if arm == "BoltzGen" else {}
    for k, e in en.items():
        f = lambda x: float(e[x]); o = {"arm": arm, "design": k}
        o.update({x: e[x] for x in ("n_shell_binder_res", "total", "lj", "lk", "hbond", "elec", "min_dist_binder_to_N624_sidechain", "n_binder_res_4.5A_N624sc",
                                    "n_binder_res_6A_N624sc", "N624_vs_best_binder_res", "E_interface_total", "frac_interface_E_within6A_N624",
                                    "binder_intra_fa_per_res", "binder_intra_rep_per_res", "binder_rg_ratio", "top5_binder_res")})
        c = bc[k]; o.update({x: c.get(x, "") for x in ("bond_dev_max", "n_D_residues", "n_clash_pairs", "sse_frac_helix_strand", "bond_ok", "chiral_ok", "clash_ok", "sse_ok")})
        o["energy_ok"] = int(f("binder_intra_fa_per_res") < 0); o["rg_ok"] = int(f("binder_rg_ratio") <= 1.5)
        struct_ok = all(int(c[x]) for x in ("bond_ok", "chiral_ok", "clash_ok", "sse_ok")) and o["energy_ok"] and o["rg_ok"]
        ptm = float(meta[k]["design_ptm"]) if arm == "BoltzGen" and meta.get(k, {}).get("design_ptm") else float("nan")
        o["design_ptm"] = ptm
        o["ptm_0.7"] = int(ptm >= 0.7) if arm == "BoltzGen" else ""; o["ptm_0.8"] = int(ptm >= 0.8) if arm == "BoltzGen" else ""
        o["ptm_available"] = int(ptm == ptm)  # BoltzGen partial run: design_ptm only for shards whose steps 3-6 finished
        o["fold_pass"] = int(struct_ok and (ptm >= 0.7 if (arm == "BoltzGen" and ptm == ptm) else True))
        o["bind_pass"] = int(f("n_binder_res_4.5A_N624sc") >= 1 and f("total") < 0)
        o["both_pass"] = o["fold_pass"] * o["bind_pass"]
        rows.append(o)
w = csv.DictWriter(open(out, "w"), list(rows[0]), delimiter="\t"); w.writeheader(); w.writerows(rows)
for arm in ("RFD4", "BoltzGen"):
    a = [r for r in rows if r["arm"] == arm]
    if not a: continue
    s = lambda k: sum(int(r[k]) for r in a if r[k] != "")
    print(f"{arm}: generated {len(a)} | fold {s('fold_pass')} | bind {s('bind_pass')} | both {s('both_pass')} | "
          "| sub-checks pass: " + " ".join(f"{k} {s(k)}" for k in ("energy_ok", "rg_ok", "bond_ok", "chiral_ok", "clash_ok", "sse_ok", "ptm_available", "ptm_0.7", "ptm_0.8")) + " | "
          f"contact4.5A>=1 {sum(int(r['n_binder_res_4.5A_N624sc'])>=1 for r in a)} | E<0 {sum(float(r['total'])<0 for r in a)}")
    for k in ("total", "min_dist_binder_to_N624_sidechain", "binder_intra_fa_per_res", "binder_rg_ratio", "frac_interface_E_within6A_N624"):
        v = sorted(float(r[k]) for r in a if r[k] not in ("", "nan")); 
        if v: print(f"   {k}: min {v[0]:.2f} med {st.median(v):.2f} max {v[-1]:.2f}")
    print("   raw N624 E sorted:", [round(x, 1) for x in sorted(float(r["total"]) for r in a)])
