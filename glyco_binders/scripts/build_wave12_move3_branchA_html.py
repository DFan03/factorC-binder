#!/usr/bin/env python3
"""Generate self-contained plain-English HTML report for Wave 12 Move 3 Branch A."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2] / "glyco_binders/results/wave12_move3_branchA"
SUMMARY_JSON = BASE_DIR / "wave12_move3_af3_summary.json"
PYMOL_DIR = BASE_DIR / "pymol"
OUT_HTML = Path(__file__).resolve().parents[2] / "docs/wave12_move3_branchA_2026-11-29.html"

FEATURED = [
    {
        "cand_id": "optc_composite_029_m02",
        "stem": "01_optc_composite_029_m02_n624_vs_bare",
        "badge": "#1 Track 4A Scaffold",
        "badge_cls": "go",
        "headline": "Cleanest fold & homodimer pass — ideal starting scaffold for Track 4A",
        "plain_why": (
            "Folds cleanly on its own (apo pLDDT 91.7), passes the self-stickiness (2x homodimer) safety check "
            "(ipTM 0.20 / 0.12), and has very low background stickiness to unglycosylated Factor C (bare ipTM 0.16). "
            "Without explicit glycan-pocket evolution, it drifts to the distant Cys/N-term patch (82.3 A from the N624 sugar), "
            "making it a blank, non-sticky chassis ready for Track 4A Deep-Polar-DE sugar steering."
        ),
        "n624_pose": "Cys/N-term (1..39), min gly 82.3 A, 0 clashes (s101)",
        "bare_pose": "Sushi 5 (629..719), bare ipTM 0.16",
    },
    {
        "cand_id": "optc_composite_025_rd02",
        "stem": "02_optc_composite_025_rd02_n624_vs_bare",
        "badge": "Clean Track 4B Swap",
        "badge_cls": "go",
        "headline": "Replaces 025_rd01 cleanly in Track 4B (lowest bare background & passes homodimer)",
        "plain_why": (
            "Fixes both liabilities of 025_rd01: apo folding improves (pLDDT 86.7 / 86.3 vs 82.6), "
            "it cleanly passes the 2x homodimer check (ipTM 0.21 / 0.14, ipSAE 0.000), and shows the lowest "
            "bare Factor C background of all 8 tested designs (bare ipTM 0.12). In full-length AF3 it settles on LCCL "
            "(40.6 A from N624 glycan) rather than locking into a deep off-target trap."
        ),
        "n624_pose": "LCCL (309..394), min gly 40.6 A (s101)",
        "bare_pose": "EGF/LCCL/CTLD (301..532), bare ipTM 0.12",
    },
    {
        "cand_id": "optc_composite_029_rd01",
        "stem": "03_optc_composite_029_rd01_n624_vs_bare",
        "badge": "Closest Approach (22.7 A)",
        "badge_cls": "warn",
        "headline": "Closest approach to N624 sugar (Sushi 5, 22.7 A), but fails homodimer check",
        "plain_why": (
            "The only design whose docked pose approaches the neighborhood of the N624 glycan (22.71 A away, "
            "docking against neighboring Sushi 5 residues 631..719 in both glycosylated and bare Factor C). "
            "Useful as a structural landmark, but ruled out as a primary Track 4 parent because it fails the "
            "2x homodimer gate (ipTM 0.36 / 0.34) and carries higher bare stickiness (0.28)."
        ),
        "n624_pose": "Sushi 5 (631..719), min gly 22.7 A (s101)",
        "bare_pose": "Sushi 5 (632..719), bare ipTM 0.28",
    },
    {
        "cand_id": "optc_composite_025_rd01",
        "stem": "04_optc_composite_025_rd01_n624_vs_bare",
        "badge": "Swapped Out (Decoy Trap)",
        "badge_cls": "stop",
        "headline": "Why we swapped 025_rd01 out of Track 4B: self-sticky & trapped far away on B-chain/SP",
        "plain_why": (
            "Two independent defects disqualify 025_rd01 as a starting point: (1) weak apo folding (82.6 / 82.7) paired "
            "with failing 2x homodimer self-association (ipTM 0.51 / 0.43), and (2) strong off-target trapping onto the "
            "C-terminal B-chain / serine-protease domain (residues 732..957, 67.6–86.1 A away from N624) regardless of "
            "whether the N624 glycan is present or absent."
        ),
        "n624_pose": "B-chain/SP (732..957), min gly 67.6 A (s102)",
        "bare_pose": "B-chain/SP (733..957), bare ipTM 0.20",
    },
]


def b64_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    apo_by_id: dict[str, list[dict]] = {}
    for r in data["apo_rows"]:
        apo_by_id.setdefault(r["cand_id"], []).append(r)
    hd_by_id: dict[str, list[dict]] = {}
    for r in data["homodimer_rows"]:
        hd_by_id.setdefault(r["cand_id"], []).append(r)
    f_by_id: dict[str, list[dict]] = {}
    for r in data["full994_rows"]:
        f_by_id.setdefault(r["cand_id"], []).append(r)

    cand_order = [
        "optc_composite_029_m02",
        "optc_composite_025_rd02",
        "optc_composite_025_rd08",
        "optc_composite_029_rd01",
        "optc_composite_029_rd13",
        "optc_composite_029_rd15",
        "optc_composite_025_rd01",
        "optc_composite_025_rd09",
    ]

    table_rows = []
    for cid in cand_order:
        apos = apo_by_id[cid]
        hds = hd_by_id[cid]
        frows = f_by_id[cid]
        n624s = [r for r in frows if r["mode"] == "full994_n624"]
        bares = [r for r in frows if r["mode"] == "full994_bare"]
        apo_mean = sum(r["apo_plddt"] for r in apos) / len(apos)
        hd_pass_all = all(r["homodimer_pass"] for r in hds)
        hd_max_ip = max(r["homodimer_ipTM"] for r in hds)
        hd_max_sae = max(r["homodimer_ipSAE"] for r in hds)
        n624_gip = max(r["n624_glycan_iptm"] for r in n624s)
        n624_c45 = max(r["m1_n624_c45"] for r in n624s)
        bare_ip = max(r["overall_iptm"] for r in bares)
        role_tag = "KEEP (Apo+HD PASS)" if (apo_mean >= 85.0 and hd_pass_all) else "SKIP (HD/Apo)"
        if cid == "optc_composite_029_m02":
            role_tag = "T4A Primary"
        elif cid == "optc_composite_025_rd02":
            role_tag = "T4B Swap (Primary)"
        elif cid == "optc_composite_029_rd01":
            role_tag = "Ref (22.7 A Sushi5)"
        elif cid == "optc_composite_025_rd01":
            role_tag = "Swapped Out (HD+Trap)"
        table_rows.append(
            f"<tr><td><code>{html.escape(cid)}</code></td>"
            f"<td>{apo_mean:.2f}</td>"
            f"<td>{'PASS' if hd_pass_all else 'FAIL'} ({hd_max_ip:.2f} / ipSAE {hd_max_sae:.3f})</td>"
            f"<td>{n624_c45} / {n624_gip:.2f}</td>"
            f"<td>{bare_ip:.2f}</td>"
            f"<td><strong>{html.escape(role_tag)}</strong></td></tr>"
        )

    cards_html = []
    for item in FEATURED:
        cid = item["cand_id"]
        apos = apo_by_id[cid]
        hds = hd_by_id[cid]
        n624s = [r for r in f_by_id[cid] if r["mode"] == "full994_n624"]
        bares = [r for r in f_by_id[cid] if r["mode"] == "full994_bare"]
        img_uri = b64_png(PYMOL_DIR / f"{item['stem']}.png")
        cards_html.append(
            f"""
            <article class="card">
              <div class="card-head">
                <div>
                  <span class="badge {item['badge_cls']}">{html.escape(item['badge'])}</span>
                  <h3><code>{html.escape(cid)}</code></h3>
                  <p class="subhead">{html.escape(item['headline'])}</p>
                </div>
                <div class="pse-pill">PyMOL: <code>{html.escape(item['stem'])}.pse</code></div>
              </div>
              <div class="card-grid">
                <img src="{img_uri}" alt="{html.escape(cid)} AF3 overlay">
                <div class="card-body">
                  <p>{html.escape(item['plain_why'])}</p>
                  <ul class="facts">
                    <li><strong>Apo fold (s101/s102):</strong> pLDDT {apos[0]['apo_plddt']:.2f} / {apos[1]['apo_plddt']:.2f} (pTM {apos[0]['apo_ptm']:.2f} / {apos[1]['apo_ptm']:.2f})</li>
                    <li><strong>2x Homodimer check:</strong> {'PASS' if all(r['homodimer_pass'] for r in hds) else 'FAIL'} (ipTM {hds[0]['homodimer_ipTM']:.2f} / {hds[1]['homodimer_ipTM']:.2f}, ipSAE {hds[0]['homodimer_ipSAE']:.3f} / {hds[1]['homodimer_ipSAE']:.3f})</li>
                    <li><strong>Glycosylated full994 (+A3G3F):</strong> {html.escape(item['n624_pose'])} | max glycan ipTM {max(r['n624_glycan_iptm'] for r in n624s):.2f}</li>
                    <li><strong>Bare full994 control:</strong> {html.escape(item['bare_pose'])} | bare ipTM {bares[0]['overall_iptm']:.2f}</li>
                  </ul>
                </div>
              </div>
            </article>
            """
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Wave 12 Move 3 Branch A — Composite Screen on Full-Length Factor C</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 32px; background: #f6f8fb; color: #1a2433; line-height: 1.55; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    header {{ background: #ffffff; border: 1px solid #dce3ee; border-radius: 14px; padding: 28px 32px; margin-bottom: 24px; }}
    h1 {{ margin: 0 0 8px 0; font-size: 26px; }}
    .meta {{ color: #52627a; font-size: 14px; margin-bottom: 16px; }}
    .summary-box {{ background: #eef5ff; border-left: 4px solid #1e62d0; padding: 16px 20px; border-radius: 8px; }}
    .summary-box p {{ margin: 6px 0; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 14px; font-size: 13px; color: #3d4b5e; }}
    .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: middle; margin-right: 5px; }}
    .card {{ background: #ffffff; border: 1px solid #dce3ee; border-radius: 14px; padding: 22px 26px; margin-bottom: 22px; }}
    .card-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 14px; }}
    .card-head h3 {{ margin: 6px 0 4px 0; font-size: 20px; }}
    .subhead {{ margin: 0; color: #415167; font-size: 15px; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .go {{ background: #e3f7ec; color: #0f6b3a; }}
    .warn {{ background: #fff4df; color: #9a5b00; }}
    .stop {{ background: #fdeaea; color: #a62626; }}
    .pse-pill {{ background: #f1f4f9; border: 1px solid #d5deeb; padding: 6px 10px; border-radius: 8px; font-size: 12px; white-space: nowrap; }}
    .card-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 22px; align-items: center; }}
    .card-grid img {{ width: 100%; border-radius: 10px; border: 1px solid #e1e7f0; background: #fff; }}
    .facts {{ padding-left: 18px; margin: 12px 0 0 0; font-size: 14px; color: #2b384c; }}
    .facts li {{ margin-bottom: 6px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #dce3ee; border-radius: 12px; overflow: hidden; font-size: 14px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e8edf5; text-align: left; }}
    th {{ background: #f1f5fa; font-weight: 600; color: #243347; }}
    @media (max-width: 900px) {{ .card-grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>Wave 12 Move 3 Branch A: Why Zero-Shot Composites Miss N624 &amp; How We Picked Track 4 Parents</h1>
      <div class="meta">Completed {html.escape(data['completed_utc'])} | Runtime: {data['elapsed_s']:.1f} s on <code>work</code> A100-80GB | 8 composites screened on intact 994-aa Factor C</div>
      <div class="summary-box">
        <p><strong>Plain-English Takeaway:</strong> All 8 zero-shot <code>RFD4 + LigandMPNN</code> composite scaffolds failed to grab the <code>N624</code> sugar on full-length 994-aa Factor C (<code>0/8</code> reached Pass 2B, <code>0</code> contacts to the <code>N624</code> glycan). Without explicit sugar-hydrogen-bonding optimization inside AF3, the binders fold reliably on their own but get pulled onto competing protein surfaces (<code>Sushi 5</code>, <code>LCCL</code>, <code>Cys/N-term</code>, or <code>B-chain/SP</code>).</p>
        <p><strong>Why Track 4 Deep-Polar-DE starts from <code>029_m02</code> &amp; <code>025_rd02</code> (instead of <code>025_rd01</code>):</strong> Only <code>3/8</code> candidates pass both standalone folding (apo pLDDT &ge; 85) and the <code>2x homodimer</code> self-association check (<code>029_m02</code>, <code>025_rd02</code>, <code>025_rd08</code>). Swapping <code>025_rd02</code> in place of <code>025_rd01</code> avoids <code>025_rd01</code>'s homodimer stickiness (<code>0.51/0.43</code>) and deep <code>B-chain/SP</code> trap, giving Track 4 clean, non-sticky scaffolds to evolve true polar sugar grip around <code>N624</code>.</p>
      </div>
      <div class="legend">
        <span><span class="swatch" style="background:#0f6bc7"></span>Binder (+N624 A3G3F pose)</span>
        <span><span class="swatch" style="background:#eb7a24"></span>Binder (Bare Factor C pose, translucent)</span>
        <span><span class="swatch" style="background:#228b22"></span>Sushi 4 (N624 = red Asn599)</span>
        <span><span class="swatch" style="background:#98fb98"></span>Sushi 5</span>
        <span><span class="swatch" style="background:#f5deb3"></span>CTLD decoy region</span>
        <span><span class="swatch" style="background:#add8e6"></span>B-chain / SP</span>
      </div>
    </header>

    {''.join(cards_html)}

    <section class="card">
      <h3>All 8 Move 3 Branch A Candidates (Source: <code>wave12_move3_af3_summary.json</code>)</h3>
      <table>
        <thead>
          <tr><th>Candidate</th><th>Apo pLDDT (mean)</th><th>2x Homodimer</th><th>N624 Contacts / Glycan ipTM</th><th>Bare ipTM</th><th>Decision</th></tr>
        </thead>
        <tbody>
          {''.join(table_rows)}
        </tbody>
      </table>
    </section>
  </div>
</body>
</html>
"""
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"WROTE {OUT_HTML} ({OUT_HTML.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
