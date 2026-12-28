"""N624 v4 pre-MPNN RFD4 raw-sequence pipeline (`0 Cys` cohort, split `0C_0P` vs `0C_hasP`).

Extracts unmodified chain-B pre-MPNN RFD4 sequences directly from `survivors_v4.tsv`
(`survivor_pdb`), filters strictly to `0` Cysteine (`'C' not in seq`), labels each
structure distinctly (`rfd4raw_0c0p_<sid>` / `rfd4_pre_mpnn_0C0P` vs
`rfd4raw_0cp_<sid>` / `rfd4_pre_mpnn_0ChasP`), records `pro_count`, `ala_frac`, and
`has_sequon`, and reuses `n624_v4.py` downstream stages (`af3in`, `score`, `mono_in`,
`mono_score`, `ctld_in`, `ctld_score`, `reglyco_merge`) while preserving `pro_count`
and `has_sequon` in `designs_v4.tsv` and `master_v4.tsv`.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_v2 as v2
import n624_v4 as v4

DEFAULT_SURVIVORS_TSV = "<DATA_ROOT>/pd/runs/2026-11-23_N624_v4_big/survivors_v4.tsv"

DES_COLS = [
    "arm", "design_id", "source_backbone", "mpnn_model", "length",
    "sequence", "ala_frac", "pro_count", "has_sequon", "design_struct",
]

_ALA_IDX = v4.MASTER_COLS.index("ala_frac") + 1
MASTER_COLS_RAW = v4.MASTER_COLS[:_ALA_IDX] + ["pro_count", "has_sequon"] + v4.MASTER_COLS[_ALA_IDX:]
# Patch v4.MASTER_COLS so delegated v4 stages preserve pro_count & has_sequon in master_v4.tsv.
v4.MASTER_COLS = MASTER_COLS_RAW

COHORT_0C0P = "rfd4_pre_mpnn_0C0P"
COHORT_0CHASP = "rfd4_pre_mpnn_0ChasP"


def extract_chain_b_ca_sequence(pdb_path: Path, expected_len: int | None = None) -> str:
    """Extract contiguous 1..L chain-B sequence from CA ATOM records, asserting 0 'X'."""
    ca_by_res: dict[int, str] = {}
    for line in pdb_path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 26 or line[21] != "B":
            continue
        if line[12:16].strip() != "CA":
            continue
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        resseq = int(line[22:26])
        if resseq in ca_by_res:
            continue
        resname = line[17:20].strip()
        ca_by_res[resseq] = v2.AA3_TO_1.get(resname, "X")

    resseqs = sorted(ca_by_res)
    assert resseqs, f"no chain B CA residues found in {pdb_path}"
    assert resseqs == list(range(1, len(resseqs) + 1)), (
        f"non-contiguous chain B CA numbering in {pdb_path}: {resseqs[:5]}..{resseqs[-5:]}"
    )
    seq = "".join(ca_by_res[i] for i in resseqs)
    assert "X" not in seq, f"unknown residue 'X' in {pdb_path}: {seq}"
    if expected_len is not None:
        assert len(seq) == expected_len, f"length mismatch in {pdb_path}: {len(seq)} != {expected_len}"
    return seq


def stage_extract(a) -> None:
    """Extract 0-Cys pre-MPNN RFD4 sequences from survivors_v4.tsv and label 0C_0P vs 0C_hasP."""
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    surv_tsv = Path(a.survivors_tsv)
    assert surv_tsv.exists(), f"missing survivors TSV: {surv_tsv}"
    surv = v2.read_tsv(surv_tsv)
    assert surv, f"empty survivors TSV: {surv_tsv}"

    surv.sort(key=lambda r: (
        -int(r.get("all3_ca_ok") or 0),
        -float(r.get("n624_buried_frac") or 0.0),
        -int(r.get("n_binder_res_4.5A_N624sc") or 0),
        -float(r.get("bsa_interface") or 0.0),
        r.get("survivor_id", ""),
    ))
    v2.write_tsv(run / "input_survivors_v4.tsv", surv)

    kept: list[dict] = []
    dropped: list[dict] = []
    for r in surv:
        sid = r["survivor_id"]
        pdb_path = Path(r["survivor_pdb"])
        assert pdb_path.exists(), f"missing survivor_pdb: {pdb_path}"
        exp_len = int(r["binder_len"]) if r.get("binder_len") else None
        seq = extract_chain_b_ca_sequence(pdb_path, expected_len=exp_len)

        cys_count = seq.count("C")
        pro_count = seq.count("P")
        ala_frac = round(seq.count("A") / len(seq), 4)
        has_sequon = int(bool(v2.SEQUON_RE.search(seq)))
        base = {
            "arm": r["arm"],
            "source_backbone": sid,
            "length": len(seq),
            "sequence": seq,
            "ala_frac": ala_frac,
            "pro_count": pro_count,
            "has_sequon": has_sequon,
            "design_struct": str(pdb_path),
        }
        if cys_count > 0:
            dropped.append({
                **base,
                "design_id": f"rfd4raw_cys_{sid}",
                "mpnn_model": "rfd4_pre_mpnn_hasCys",
                "violations": f"Cys({cys_count})",
            })
            continue

        if pro_count == 0:
            design_id = f"rfd4raw_0c0p_{sid}"
            cohort = COHORT_0C0P
        else:
            design_id = f"rfd4raw_0cp_{sid}"
            cohort = COHORT_0CHASP
        kept.append({**base, "design_id": design_id, "mpnn_model": cohort})

    if a.max_designs > 0:
        kept = kept[: a.max_designs]

    assert all("C" not in r["sequence"] for r in kept), "Hard 0 Cys check failed in kept rows"
    n_0c0p = sum(1 for r in kept if r["mpnn_model"] == COHORT_0C0P)
    n_0cp = sum(1 for r in kept if r["mpnn_model"] == COHORT_0CHASP)
    n_seq = sum(1 for r in kept if int(r["has_sequon"]) == 1)

    v2.write_tsv(run / "designs_v4.tsv", kept, DES_COLS)
    v2.write_tsv(run / "designs_v4_dropped.tsv", dropped, DES_COLS + ["violations"])
    print(
        f"[v4_rfd4raw:extract] input_survivors={len(surv)} | dropped_cys={len(dropped)} | "
        f"kept_0C={len(kept)} (0C_0P={n_0c0p}, 0C_hasP={n_0cp}, has_sequon={n_seq}, 0 Cys verified)"
    )


def _cohort_label(r: dict) -> str:
    if r.get("mpnn_model") == COHORT_0C0P:
        return "0C_0P"
    if r.get("mpnn_model") == COHORT_0CHASP:
        return "0C_hasP"
    return r.get("mpnn_model") or "unknown"


def _cohort_metrics(rows_des: list[dict], rows_mst: list[dict]) -> dict[str, int | float]:
    mst_by_id = {r["design_id"]: r for r in rows_mst}
    sub_mst = [mst_by_id[r["design_id"]] for r in rows_des if r["design_id"] in mst_by_id]
    scored = [r for r in sub_mst if r.get("status") in ("ok", "prepass_filtered")]
    ok = [r for r in sub_mst if r.get("status") == "ok"]
    passers = [r for r in sub_mst if v4._is_buried_intact_passer(r)]
    return {
        "n_des": len(rows_des),
        "n_sequon": sum(1 for r in rows_des if str(r.get("has_sequon")) == "1"),
        "mean_ala_pct": 100.0 * statistics.mean(float(r["ala_frac"]) for r in rows_des) if rows_des else 0.0,
        "mean_pro": statistics.mean(float(r["pro_count"]) for r in rows_des) if rows_des else 0.0,
        "n_scored": len(scored),
        "n_onsite": sum(1 for r in scored if int(float(r.get("n_c45_unrelaxed") or 0)) >= 1),
        "n_intact": sum(1 for r in scored if r.get("intact_clash_ok") == "1"),
        "n_ok": len(ok),
        "n_pass": len(passers),
        "n_both07": sum(1 for r in passers if str(r.get("both_pass_0.7")) == "1"),
        "n_soft": sum(1 for r in passers if str(r.get("v4_soft_pass")) == "1"),
        "n_complex": sum(1 for r in passers if str(r.get("v4_complex_pass")) == "1"),
        "n_mono": sum(1 for r in passers if str(r.get("mono_fold_ok")) == "1"),
        "n_final": sum(1 for r in passers if str(r.get("v4_final_pass")) == "1"),
        "n_ctld_stay": sum(1 for r in passers if str(r.get("arm2_stays_on_n624")) == "1"),
        "n_reg_all": sum(
            1 for r in passers
            if r.get("reglyco_n_glycans_total") and r.get("reglyco_n_glycans_blocked") == r.get("reglyco_n_glycans_total")
        ),
    }


def _fmt_f(val: object, digits: int = 2) -> str:
    if val is None or val == "":
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if f != f:
        return "—"
    return f"{f:.{digits}f}"


def _build_cohort_table(des: list[dict], mst: list[dict]) -> list[str]:
    d_0c0p = [r for r in des if r.get("mpnn_model") == COHORT_0C0P]
    d_0cp = [r for r in des if r.get("mpnn_model") == COHORT_0CHASP]
    m_0c0p = _cohort_metrics(d_0c0p, mst)
    m_0cp = _cohort_metrics(d_0cp, mst)
    m_tot = _cohort_metrics(des, mst)

    rows_spec = [
        ("Designs (`0 Cys`)", "n_des"),
        ("Has `N-X-S/T` sequon (`has_sequon == 1`)", "n_sequon"),
        ("AF3 Sushi4 (`574-636`) scored", "n_scored"),
        ("Pre-score on-site (`n_c45 >= 1`)", "n_onsite"),
        ("Pre-score 4-model `intact_clash_ok`", "n_intact"),
        ("Pre-passers relaxed (`tmol FastRelax`)", "n_ok"),
        ("**`v4_buried_intact_pass`** (`fold & bind@0.75 & intact`)", "n_pass"),
        ("`both_pass_0.7`", "n_both07"),
        ("`v4_soft_pass`", "n_soft"),
        ("`v4_complex_pass`", "n_complex"),
        ("AF3 monomer `mono_fold_ok` (`pLDDT>=80, RMSD<=2.0`)", "n_mono"),
        ("`v4_final_pass` (`v4_complex_pass & mono_fold_ok`)", "n_final"),
        ("CTLD competition `arm2_stays_on_n624 == 1`", "n_ctld_stay"),
        ("ReGlyco all glycans blocked", "n_reg_all"),
    ]
    lines = [
        "| Metric | `0C_0P` (`rfd4_pre_mpnn_0C0P`) | `0C_hasP` (`rfd4_pre_mpnn_0ChasP`) | Total (`0 Cys`) |",
        "|---|---:|---:|---:|",
    ]
    for label, key in rows_spec:
        lines.append(f"| {label} | {m_0c0p[key]} | {m_0cp[key]} | {m_tot[key]} |")
    lines.append(f"| Mean Ala fraction | {m_0c0p['mean_ala_pct']:.1f}% | {m_0cp['mean_ala_pct']:.1f}% | {m_tot['mean_ala_pct']:.1f}% |")
    lines.append(f"| Mean Pro count | {m_0c0p['mean_pro']:.2f} | {m_0cp['mean_pro']:.2f} | {m_tot['mean_pro']:.2f} |")
    lines.append("")
    return lines


def _rank_rows(rows: list[dict]) -> list[dict]:
    out = list(rows)
    out.sort(key=lambda r: (
        -int(v4._is_buried_intact_passer(r)),
        -int(str(r.get("arm2_stays_on_n624")) == "1"),
        -int(str(r.get("mono_fold_ok")) == "1"),
        -float(r.get("ipsae_min") or 0.0),
        -float(r.get("iptm") or 0.0),
    ))
    return out


def stage_report(a) -> None:
    """Write V4_REPORT.md and RFD4RAW_SUMMARY.md with 0C_0P vs 0C_hasP breakdown."""
    run = Path(a.run)
    in_surv = v2.read_tsv(run / "input_survivors_v4.tsv")
    des = v2.read_tsv(run / "designs_v4.tsv")
    drp = v2.read_tsv(run / "designs_v4_dropped.tsv")
    mst = v2.read_tsv(run / "master_v4.tsv")
    timings = v2.read_tsv(run / "timings.tsv")

    n_in = len(in_surv) if in_surv else len(des) + len(drp)
    m_tot = _cohort_metrics(des, mst)
    passers = _rank_rows([r for r in mst if v4._is_buried_intact_passer(r)])

    lines = [
        f"# N624 v4 Pre-MPNN RFD4 Report (`{run.name}`)",
        "",
        "Unmodified pre-MPNN RFD4 co-designed chain-B sequences from `2026-11-23_N624_v4_big/survivors_v4.tsv`",
        "(filtered strictly to `0 Cys`; split into `0C_0P` vs `0C_hasP`; no `Pro`/`Ala`/`N-X-S/T` exclusions).",
        "",
        "## 1. Pipeline Funnel",
        "",
        "| Stage | Metric | Count | Rate |",
        "|---|---|---:|---:|",
        f"| Input (`v4_big` survivors) | Intact-clean RFD4 `arm2` survivors | {n_in} | 100.0% |",
        f"| Cys filter | Dropped (`Cys > 0`) | {len(drp)} | {100.0 * len(drp) / max(1, n_in):.1f}% |",
        f"| Kept (`0 Cys` pre-MPNN) | Total (`0C_0P` + `0C_hasP`) | **{len(des)}** | **{100.0 * len(des) / max(1, n_in):.1f}%** |",
        f"| AF3 Sushi4 (`574-636`) | Complexes scored | {m_tot['n_scored']} | {100.0 * m_tot['n_scored'] / max(1, len(des)):.1f}% |",
        f"| Pre-score | On-site (`n_c45 >= 1`) | {m_tot['n_onsite']} | {100.0 * m_tot['n_onsite'] / max(1, m_tot['n_scored']):.1f}% |",
        f"| Pre-score | 4-model `intact_clash_ok` | {m_tot['n_intact']} | {100.0 * m_tot['n_intact'] / max(1, m_tot['n_scored']):.1f}% |",
        f"| `tmol FastRelax` | Pre-passers relaxed (`intact & c45>=1 & bur>=0.60`) | {m_tot['n_ok']} | {100.0 * m_tot['n_ok'] / max(1, m_tot['n_scored']):.1f}% |",
        f"| **Hard Gate** | **`v4_buried_intact_pass`** (`fold & bind@0.75 & intact`) | **{m_tot['n_pass']}** | **{100.0 * m_tot['n_pass'] / max(1, m_tot['n_scored']):.1f}%** |",
        f"| Quality tiers | `both_pass_0.7` / `v4_soft_pass` / `v4_complex_pass` | {m_tot['n_both07']} / {m_tot['n_soft']} / {m_tot['n_complex']} | — |",
        f"| AF3 Monomer | `mono_fold_ok` (`pLDDT>=80, RMSD<=2.0 A`) among passers | {m_tot['n_mono']} / {m_tot['n_pass']} | {100.0 * m_tot['n_mono'] / max(1, m_tot['n_pass']):.1f}% |",
        f"| Final strict | `v4_final_pass` (`v4_complex_pass & mono_fold_ok`) | {m_tot['n_final']} | — |",
        f"| CTLD Competition (`arm2`) | **`arm2_stays_on_n624 == 1`** (`c45>=2 & bur>=0.75`) | **{m_tot['n_ctld_stay']} / {m_tot['n_pass']}** | **{100.0 * m_tot['n_ctld_stay'] / max(1, m_tot['n_pass']):.1f}%** |",
        f"| ReGlyco v2 | All glycans blocked (`n_blocked == n_total`) | {m_tot['n_reg_all']} / {m_tot['n_pass']} | {100.0 * m_tot['n_reg_all'] / max(1, m_tot['n_pass']):.1f}% |",
        "",
        "## 2. Cohort Breakdown (`0C_0P` vs `0C_hasP`)",
        "",
        *_build_cohort_table(des, mst),
    ]

    if timings:
        tot_s = sum(int(float(t.get("wall_sec") or 0)) for t in timings)
        lines += [
            "## 3. Stage Wall Times",
            "",
            "| Stage | Start (UTC) | End (UTC) | Wall Time |",
            "|---|---|---|---:|",
        ]
        for t in timings:
            ws = int(float(t.get("wall_sec") or 0))
            lines.append(f"| {t['stage']} | {t['start_utc']} | {t['end_utc']} | {ws // 60}m {ws % 60:02d}s ({ws}s) |")
        lines.append(f"| **TOTAL** | — | — | **{tot_s // 3600}h {(tot_s % 3600) // 60:02d}m {tot_s % 60:02d}s ({tot_s}s)** |")
        lines.append("")

    lines += [
        f"## 4. Ranked Buried Intact-Clean Passers (`v4_buried_intact_pass == 1`, N={len(passers)})",
        "",
        "| Rank | Design ID | Cohort | Pro | Seq | Ala% | Len | S4 ipTM | S4 ipSAE | S4 iPAE | RMSD | N624 Bur | E_N624 | Mono pLDDT/RMSD | arm2 ipTM | arm2 ipSAE | arm2 Bur | arm2 Stay | ReGlyco v2 | Glycans Blk |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(passers, 1):
        mono_s = f"{_fmt_f(r.get('mono_plddt'))}/{_fmt_f(r.get('mono_rmsd_to_bound'))}" if r.get("mono_plddt", "") != "" else "—"
        reg_blk = f"{r.get('reglyco_n_glycans_blocked', '—')}/{r.get('reglyco_n_glycans_total', '—')}"
        ala_pct = f"{100.0 * float(r['ala_frac']):.1f}%" if r.get("ala_frac", "") != "" else "—"
        lines.append(
            f"| {i} | `{r['design_id']}` | `{_cohort_label(r)}` | {r.get('pro_count', '')} | {r.get('has_sequon', '')} | "
            f"{ala_pct} | {r.get('length', '')} | {_fmt_f(r.get('iptm'))} | {_fmt_f(r.get('ipsae_min'))} | "
            f"{_fmt_f(r.get('min_ipae'))} | {_fmt_f(r.get('rmsd_binder_ca'))} | {_fmt_f(r.get('n624_buried_frac'))} | "
            f"{_fmt_f(r.get('E_n624_10A'))} | {mono_s} | {_fmt_f(r.get('arm2_iptm'))} | {_fmt_f(r.get('arm2_ipsae_min'))} | "
            f"{_fmt_f(r.get('arm2_n624_buried'))} | **{r.get('arm2_stays_on_n624', '0')}** | "
            f"{_fmt_f(r.get('reglyco_v2_frac17'), 3)} | {reg_blk} |"
        )
    lines.append("")

    out_v4 = run / "V4_REPORT.md"
    out_v4.write_text("\n".join(lines))

    # RFD4RAW_SUMMARY.md: focused 0C_0P vs 0C_hasP comparison + top candidates (including relaxed non-passers if sparse)
    sum_lines = [
        f"# N624 v4 Pre-MPNN RFD4 Cohort Summary (`{run.name}`)",
        "",
        f"- Input `v4_big` survivors: `{n_in}` (`{len(drp)}` dropped for `Cys > 0`; `{len(des)}` kept with `0 Cys`).",
        f"- Cohorts: `0C_0P` (`rfd4_pre_mpnn_0C0P`) = `{sum(1 for r in des if r.get('mpnn_model') == COHORT_0C0P)}`, "
        f"`0C_hasP` (`rfd4_pre_mpnn_0ChasP`) = `{sum(1 for r in des if r.get('mpnn_model') == COHORT_0CHASP)}`.",
        f"- Overall `v4_buried_intact_pass == 1`: `{m_tot['n_pass']}` (`arm2_stays_on_n624 == 1`: `{m_tot['n_ctld_stay']}`).",
        "",
        "## Cohort Breakdown (`0C_0P` vs `0C_hasP`)",
        "",
        *_build_cohort_table(des, mst),
        "## Top Candidates per Cohort (up to 15 per cohort, ranked by pass -> ipSAE -> ipTM)",
        "",
    ]
    for cohort_name, model_tag in (("`0C_0P` (`rfd4_pre_mpnn_0C0P`)", COHORT_0C0P), ("`0C_hasP` (`rfd4_pre_mpnn_0ChasP`)", COHORT_0CHASP)):
        sub = _rank_rows([r for r in mst if r.get("mpnn_model") == model_tag])[:15]
        sum_lines += [
            f"### {cohort_name}",
            "",
            "| Rank | Design ID | Status | Pro | Seq | ipTM | ipSAE | iPAE | RMSD | PreBur | PostBur | Intact | Pass | arm2 Stay |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for i, r in enumerate(sub, 1):
            sum_lines.append(
                f"| {i} | `{r['design_id']}` | {r.get('status', '')} | {r.get('pro_count', '')} | {r.get('has_sequon', '')} | "
                f"{_fmt_f(r.get('iptm'))} | {_fmt_f(r.get('ipsae_min'))} | {_fmt_f(r.get('min_ipae'))} | "
                f"{_fmt_f(r.get('rmsd_binder_ca'))} | {_fmt_f(r.get('n624_buried_unrelaxed'))} | "
                f"{_fmt_f(r.get('n624_buried_frac'))} | {r.get('intact_clash_ok', '—')} | "
                f"**{r.get('v4_buried_intact_pass', '0')}** | {r.get('arm2_stays_on_n624', '—')} |"
            )
        sum_lines.append("")

    out_sum = run / "RFD4RAW_SUMMARY.md"
    out_sum.write_text("\n".join(sum_lines))
    print(f"[v4_rfd4raw:report] wrote {out_v4} and {out_sum} ({len(passers)} passers, {m_tot['n_ctld_stay']} CTLD-resistant)")


def stage_af3in(a) -> None:
    v4.stage_af3in(a)


def stage_score(a) -> None:
    v4.stage_score(a)


def stage_mono_in(a) -> None:
    v4.stage_mono_in(a)


def stage_mono_score(a) -> None:
    v4.stage_mono_score(a)


def stage_ctld_in(a) -> None:
    v4.stage_ctld_in(a)


def stage_ctld_score(a) -> None:
    v4.stage_ctld_score(a)


def stage_reglyco_merge(a) -> None:
    v4.stage_reglyco_merge(a)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[
        "extract", "af3in", "score",
        "mono_in", "mono_score", "ctld_in", "ctld_score", "reglyco_merge", "report",
    ])
    ap.add_argument("--run", required=True)
    ap.add_argument("--survivors-tsv", default=DEFAULT_SURVIVORS_TSV)
    ap.add_argument("--max-designs", type=int, default=0)
    ap.add_argument("--full-cif", default=v2.FULL_CIF)
    ap.add_argument("--msa-json", default=v2.MSA_JSON)
    ap.add_argument("--min-pre-buried", type=float, default=0.60)
    ap.add_argument("--max-relax", type=int, default=0)
    ap.add_argument("--min-buried", type=float, default=0.75)
    ap.add_argument("--min-ipsae", type=float, default=0.65)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu-workers", type=int, default=16)
    a = ap.parse_args(argv)
    t0 = time.time()
    globals()[f"stage_{a.stage}"](a)
    print(f"[v4_rfd4raw:{a.stage}] wall={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
