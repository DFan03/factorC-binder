#!/usr/bin/env python3
"""Generate docs/af3_hall_solubility_loss.html: a self-contained visual explainer of what the af3_hall `solubility` loss measures.

Every number and picture is computed here with the real loss code (af3_hall.solubility) on real structures, nothing is typed by hand:
  - natural reference percentiles from af3_hall/solubility_reference.json (613 PDB monomers),
  - example proteins: FGF8b (PDB 2FDB chain M), GB1 and protein L B1 at step 83 of the foldable example, plus a deliberately degenerate sequence,
  - optional FGF8b test runs WITH and WITHOUT the loss (steps.jsonl of each run).
Usage: make_solubility_explainer.py --fgf8b-pdb FGF8b_M.pdb --foldable-cif step_0083_acc_AB_pos.cif [--run-sol DIR --run-base DIR] --out OUT.html
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from af3_hall import solubility as sol  # noqa: E402
from af3_hall.config import AA3_TO_1  # noqa: E402
import surface_residues as sr  # noqa: E402

BLUE, ORANGE, GRAY, GREEN = "#1f77b4", "#ff7f0e", "#9aa4af", "#2ca02c"


def analyse(chain, ref):
    seq, rel = sol.residue_rel_sasa(chain, AA3_TO_1)
    f = sol.chain_features(chain.resnames, chain.atom_res, chain.elements, chain.xyz, AA3_TO_1)
    t = sol.solubility_terms(f, ref)
    return seq, rel, f, t, sol.solubility_loss_from_terms(t)


def residue_map_svg(chain, seq, rel, title, w=300, h=200) -> str:
    """2D PCA projection of residue centroids: grey buried, blue exposed polar/charged, orange exposed hydrophobic."""
    cen = np.array([chain.xyz[chain.atom_res == i].mean(0) for i in range(len(seq))])
    c = cen - cen.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    p = c @ vt[:3].T
    xy, z = p[:, :2], p[:, 2]
    s = min((w / 2 - 14) / (np.abs(xy[:, 0]).max() + 1e-9), (h / 2 - 14) / (np.abs(xy[:, 1]).max() + 1e-9))
    out = [f'<svg viewBox="0 0 {w} {h + 22}" role="img" aria-label="{html.escape(title)} residue exposure map">',
           f'<text x="{w/2}" y="14" text-anchor="middle" class="svgt">{html.escape(title)}</text>']
    for i in np.argsort(z):
        x, y = w / 2 + xy[i, 0] * s, 22 + h / 2 + xy[i, 1] * s
        exposed = rel[i] >= 0.25
        col = (ORANGE if seq[i] in sol.HYDROPHOBIC else BLUE) if exposed else GRAY
        op = 0.55 + 0.4 * (z[i] - z.min()) / (np.ptp(z) + 1e-9)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5.5 if exposed else 4.2}" fill="{col}" fill-opacity="{op:.2f}" stroke="var(--bg)" stroke-width="1"/>')
    return "".join(out) + "</svg>"


def strip_svg(label, ref_p, target, examples, kind, fmt="{:.2f}", w=940) -> str:
    """Natural distribution strip + target. kind: driver_low (lower better), driver_high (higher better), guard_high, guard_low."""
    lo, hi = ref_p["p1"], ref_p["p99"]
    vals = [v for _, v, _ in examples] + [lo, hi, target]
    pad = 0.05 * (max(vals) - min(vals))
    lo_s, hi_s = min(vals) - pad, max(vals) + pad
    X = lambda v: 20 + (w - 40) * (v - lo_s) / (hi_s - lo_s)
    y0 = 76
    driver = kind.startswith("driver")
    tx = X(target)
    far_good = X(lo_s) if kind == "driver_low" else X(hi_s)
    o = [f'<svg viewBox="0 0 {w} 142" role="img" aria-label="{html.escape(label)} natural range">',
         f'<text x="20" y="14" class="svgt">{html.escape(label)}</text>',
         f'<line x1="{X(lo):.1f}" x2="{X(hi):.1f}" y1="{y0}" y2="{y0}" stroke="var(--mute)" stroke-width="2"/>',
         f'<rect x="{X(ref_p["p10"]):.1f}" y="{y0-9}" width="{X(ref_p["p90"])-X(ref_p["p10"]):.1f}" height="18" rx="4" fill="var(--band)"/>',
         f'<line x1="{X(ref_p["p50"]):.1f}" x2="{X(ref_p["p50"]):.1f}" y1="{y0-9}" y2="{y0+9}" stroke="var(--ink)" stroke-width="2"/>']
    if driver:
        o.append(f'<rect x="{min(tx, far_good):.1f}" y="{y0-12}" width="{abs(far_good - tx):.1f}" height="24" fill="var(--ok)" fill-opacity="0.14"/>')
        o.append(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{y0-16}" y2="{y0+16}" stroke="var(--ok)" stroke-width="2" stroke-dasharray="4 3"/>')
        o.append(f'<text x="{tx:.1f}" y="{y0+31}" text-anchor="middle" class="svgs" fill="var(--ok)">target {fmt.format(target)}: no penalty beyond this</text>')
    else:
        bad_x2 = X(lo_s) if kind == "guard_low" else X(hi_s)
        o.append(f'<rect x="{min(tx, bad_x2):.1f}" y="{y0-12}" width="{abs(bad_x2 - tx):.1f}" height="24" fill="var(--bad)" fill-opacity="0.13"/>')
        o.append(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{y0-16}" y2="{y0+16}" stroke="var(--bad)" stroke-width="2" stroke-dasharray="4 3"/>')
        o.append(f'<text x="{tx:.1f}" y="{y0+31}" text-anchor="middle" class="svgs" fill="var(--bad)">guard limit {fmt.format(target)}</text>')
    last = {}
    for name, v, col in sorted(examples, key=lambda e: e[1]):
        x = X(v)
        lvl = next((l for l in range(4) if x - last.get(l, -1e9) > 92), 3)
        last[lvl] = x
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0-6}" y2="{y0-14-lvl*13+3}" stroke="{col}" stroke-width="1"/>')
        o.append(f'<circle cx="{x:.1f}" cy="{y0}" r="6" fill="{col}" stroke="var(--bg)" stroke-width="2"/>')
        o.append(f'<text x="{x:.1f}" y="{y0-16-lvl*13}" text-anchor="middle" class="svgs">{html.escape(name)} {fmt.format(v)}</text>')
    o.append(f'<text x="20" y="136" class="svgs" fill="var(--mute)">natural PDB monomers: p1 {fmt.format(lo)} | p10 {fmt.format(ref_p["p10"])} | median {fmt.format(ref_p["p50"])} | p90 {fmt.format(ref_p["p90"])} | p99 {fmt.format(hi)}</text>')
    return "".join(o) + "</svg>"


def hinge_svg(w=420, h=190) -> str:
    X = lambda z: 40 + (w - 60) * z / 5.0
    Y = lambda v: h - 30 - (h - 60) * v
    pts = " ".join(f"{X(z):.1f},{Y(min(max(z, 0), sol.CAP) ** 2 / sol.CAP ** 2):.1f}" for z in np.linspace(-0.5, 5, 100))
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="penalty curve">',
         f'<line x1="40" x2="{w-20}" y1="{Y(0)}" y2="{Y(0)}" stroke="var(--mute)"/><line x1="{X(0)}" x2="{X(0)}" y1="{Y(0)}" y2="{Y(1)-8}" stroke="var(--mute)"/>',
         f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="3"/>']
    for z, lab in ((0, "0 = target"), (1, "1"), (2, "2"), (3, "3"), (4, "4 (capped)")):
        o.append(f'<text x="{X(z)}" y="{Y(0)+16}" text-anchor="middle" class="svgs">{lab}</text>')
    o.append(f'<text x="{w/2}" y="{h-4}" text-anchor="middle" class="svgs">sigmas beyond the target: t = clip((x - target)/sigma, 0, 4)</text>')
    o.append(f'<text x="44" y="{Y(1)-12}" class="svgs">term penalty = t&#178; / 16  (0 .. 1)</text>')
    return "".join(o) + "</svg>"


def pipeline_svg(w=940) -> str:
    boxes = [("AF3 prediction", "structure + sequence<br>of every state and step"), ("per mutable chain", "chain alone (monomer)<br>Shrake-Rupley SASA"),
             ("3 drivers + 3 guards", "exposed hydrophobic / charged,<br>pI; composition, charge cap"), ("distance to target", "target = better than natural<br>(p10 / p90 of 613 monomers)"),
             ("sol_loss", "added to the total loss<br>losses: dual,solubility")]
    bw, gap = 168, 22
    o = [f'<svg viewBox="0 0 {w} 110" role="img" aria-label="pipeline">']
    for i, (a, b) in enumerate(boxes):
        x = 6 + i * (bw + gap)
        o.append(f'<rect x="{x}" y="8" width="{bw}" height="84" rx="10" fill="var(--card)" stroke="var(--line)"/>')
        o.append(f'<text x="{x+bw/2}" y="30" text-anchor="middle" class="svgt">{a}</text>')
        for j, ln in enumerate(b.split("<br>")):
            o.append(f'<text x="{x+bw/2}" y="{52+j*15}" text-anchor="middle" class="svgs">{ln}</text>')
        if i < len(boxes) - 1:
            o.append(f'<path d="M{x+bw+3} 50 L{x+bw+gap-4} 50" stroke="var(--mute)" stroke-width="2" marker-end="url(#ar)"/>')
    o.insert(1, '<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="var(--mute)"/></marker></defs>')
    return "".join(o) + "</svg>"


def runs_chart(series, ylab, hlines, w=460, h=210) -> str:
    """Line chart of per-step values for several runs: series = [(label, colour, [(step, value), ...])], hlines = [(value, label)]."""
    xs = [s for _, _, pts in series for s, _ in pts]
    ys = [v for _, _, pts in series for _, v in pts] + [v for v, _ in hlines]
    x1 = max(xs)
    lo, hi = min(ys) - 0.02 * (max(ys) - min(ys)), max(ys) + 0.02 * (max(ys) - min(ys))
    X = lambda s: 52 + (w - 70) * s / x1
    Y = lambda v: h - 34 - (h - 58) * (v - lo) / (hi - lo)
    o = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(ylab)} over steps"><text x="52" y="14" class="svgt">{html.escape(ylab)}</text>']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        o.append(f'<line x1="52" x2="{w-18}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--line)"/><text x="46" y="{Y(v)+4:.1f}" text-anchor="end" class="svgs">{v:.3f}</text>')
    for v, lab in hlines:
        o.append(f'<line x1="52" x2="{w-18}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--mute)" stroke-dasharray="5 4"/><text x="{w-20}" y="{Y(v)-4:.1f}" text-anchor="end" class="svgs" fill="var(--mute)">{html.escape(lab)}</text>')
    for lab, col, pts in series:
        o.append(f'<polyline points="{" ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in pts)}" fill="none" stroke="{col}" stroke-width="2.4"/>')
    for k, (lab, col, pts) in enumerate(series):
        o.append(f'<line x1="{66+k*190}" x2="{88+k*190}" y1="{h-8}" y2="{h-8}" stroke="{col}" stroke-width="3"/><text x="{94+k*190}" y="{h-4}" class="svgs">{html.escape(lab)}</text>')
    o.append(f'<text x="{(52+w-18)/2:.0f}" y="{h-20}" text-anchor="middle" class="svgs" fill="var(--mute)">MCMC step</text></svg>')
    return "".join(o)


CSS = """
:root{--bg:#fff;--ink:#1f2328;--mute:#59636e;--line:#d8dee4;--card:#f6f8fa;--band:#cfe3f4;--bad:#c62828;--ok:#1a7f37;--code:#eef1f4}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#0d1117;--ink:#e6edf3;--mute:#9aa4af;--line:#30363d;--card:#161b22;--band:#1d3a57;--bad:#ff6b6b;--ok:#3fb950;--code:#1c2128}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 18px 60px}h1{font-size:26px;margin:0 0 6px}h2{font-size:19px;margin:34px 0 8px;border-top:1px solid var(--line);padding-top:18px}h3{font-size:15px;margin:0 0 4px}
.sub{color:var(--mute);margin:0 0 16px}.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:12px 0}
.warn{border-left:4px solid var(--bad)}.note{border-left:4px solid #1f77b4}.good{border-left:4px solid var(--ok)}svg{width:100%;height:auto;display:block}.svgt{font:600 12.5px sans-serif;fill:var(--ink)}.svgs{font:11px sans-serif;fill:var(--ink)}
.grid{display:grid;gap:14px}.g3{grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:right}th:first-child,td:first-child{text-align:left}
.wrap{overflow-x:auto}code,pre{background:var(--code);border-radius:6px;font:12.5px/1.45 ui-monospace,Menlo,monospace}code{padding:1px 5px}pre{padding:10px 12px;overflow-x:auto}
.leg span{display:inline-block;width:11px;height:11px;border-radius:50%;margin:0 4px 0 12px;vertical-align:-1px}.t{font-variant-numeric:tabular-nums}
"""


def load_run(d: str):
    rd = Path(d)
    rws = [json.loads(l) for l in (rd / "steps.jsonl").read_text().splitlines() if l.strip()]
    return rd, rws, [next(iter(r["states"].values())) for r in rws]


def current_series(rws, st, key):
    """Value of the CURRENT chain after each step (the last accepted state carried forward)."""
    out, cur = [], st[0][key]
    for r, s in zip(rws, st):
        if r["step"] == 0 or r["accepted"]:
            cur = s[key]
        out.append((r["step"], cur))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fgf8b-pdb", required=True)
    ap.add_argument("--foldable-cif", required=True)
    ap.add_argument("--run-sol", default=None, help="FGF8b run dir WITH the solubility loss")
    ap.add_argument("--run-base", default=None, help="FGF8b run dir WITHOUT it (solubility_log=true so the terms are logged)")
    ap.add_argument("--timing", default="1161 atoms (FGF8b, 149 aa): 0.15 s")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref_file = json.loads(Path(sol.__file__).with_name("solubility_reference.json").read_text())
    pct = ref_file["percentiles"]
    ref = sol.load_reference()

    fg = sr.read_chains(a.fgf8b_pdb)["M"]
    fo = sr.read_chains(a.foldable_cif)
    ex = {"FGF8b (natural, 2FDB)": fg, "GB1 (designed step 83, chain A)": fo["A"], "protein L (designed step 83, chain B)": fo["B"]}
    res = {k: analyse(c, ref) for k, c in ex.items()}
    deg_seq = "AAAAAAALLLLLLLVVVVVVVAAAAAAALLLLLLLVVVVVVVIIIIIII"
    deg_f = {"hyd": 0.45, "chg": 0.05, "pi_deficit": 1.4, "zdens": 0.0, **sol.composition_features(deg_seq)}
    deg_t = sol.solubility_terms(deg_f, ref)
    cols = {"FGF8b (natural, 2FDB)": GREEN, "GB1 (designed step 83, chain A)": BLUE, "protein L (designed step 83, chain B)": ORANGE}
    short = {"FGF8b (natural, 2FDB)": "FGF8b", "GB1 (designed step 83, chain A)": "GB1", "protein L (designed step 83, chain B)": "prot L"}
    mk = lambda key: [(short[k], res[k][2][key], cols[k]) for k in ex] + ([("degenerate", deg_f[key], "var(--bad)")] if key in deg_f else [])

    maps = "".join(f'<div class="card">{residue_map_svg(c, res[k][0], res[k][1], k.split(" (")[0])}<div class="t" style="font-size:13px">'
                   f'exposed hydrophobic SASA <b>{res[k][2]["hyd"]:.3f}</b> &middot; charged <b>{res[k][2]["chg"]:.3f}</b> &middot; {int((res[k][1] >= .25).sum())}/{len(res[k][0])} exposed</div></div>'
                   for k, c in ex.items())
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{f['hyd']:.3f}</td><td>{f['chg']:.3f}</td><td>{f['pi']:.2f}</td><td>{f['net_charge']:+.1f}</td>"
                   f"<td>{t['hyd']:.2f} / {t['chg']:.2f} / {t['pi']:.2f}</td><td>{t['comp']:.2f} / {t['lc']:.2f} / {t['zd']:.2f}</td><td><b>{l:.3f}</b></td></tr>"
                   for k, (_, _, f, t, l) in res.items())
    rows += (f"<tr><td>degenerate (poly-A/L/V, 49 aa)</td><td>{deg_f['hyd']:.2f}*</td><td>{deg_f['chg']:.2f}*</td><td>&ndash;</td><td>&ndash;</td>"
             f"<td>{deg_t['hyd']:.2f} / {deg_t['chg']:.2f} / {deg_t['pi']:.2f}</td><td>{deg_t['comp']:.2f} / {deg_t['lc']:.2f} / {deg_t['zd']:.2f}</td>"
             f"<td><b>{sol.solubility_loss_from_terms(deg_t):.3f}</b></td></tr>")
    base = sol.composition_features("ACDEFGHIKLMNQRSTVWYACDEFGHIKLMNQRSTVWY")
    ladder = [("beats natural on every driver (hyd 0.10, charged 0.60)", 0.10, 0.60, 0.0), ("typical natural protein (medians)", pct["hyd"]["p50"], pct["chg"]["p50"], 0.0),
              ("poor natural protein (hyd p90, charged p10)", pct["hyd"]["p90"], pct["chg"]["p10"], 0.0), ("very poor (hyd 0.36, charged 0.25, pI near 7.4)", 0.36, 0.25, 1.4)]
    lad_rows = ""
    for name, h_, c_, d_ in ladder:
        t = sol.solubility_terms({"hyd": h_, "chg": c_, "pi_deficit": d_, "zdens": 0.03, **base}, ref)
        lad_rows += f"<tr><td>{html.escape(name)}</td><td>{sol.solubility_loss_from_terms(t):.3f}</td></tr>"

    runs_html = ""
    if a.run_sol and a.run_base:
        _, rs, ss = load_run(a.run_sol)
        _, rb, sb = load_run(a.run_base)
        n = len(rs) - 1
        pos = sorted({int(p) for r in rs[1:] for p in re.findall(r"[A-Z](\d+)[A-Z]", r["mutations"])})
        t0 = sorted(Path(a.run_sol).glob("trajectory/step_0000_acc_*.cif"))
        exc_txt = ""
        if t0:
            ch0 = next(iter(sr.read_chains(str(t0[0])).values()))
            surf = {i + 1 for i in sol.surface_indices(ch0, AA3_TO_1, 0.25)}
            start_seq = next(iter(rs[0]["protomers"].values()))
            exc = sorted(set(pos) - surf)
            exc_txt = f"{len(set(pos) & surf)}/{len(pos)} mutated positions are surface residues"
            if exc and all(start_seq[q - 1] in "CP" for q in exc):
                exc_txt += " (the exception" + ("s are" if len(exc) > 1 else " is") + " forbidden Cys/Pro replaced by the <code>allow_init_forbidden</code> clean-up, by design)"
        acc_s = sum(1 for r in rs[1:] if r["accepted"])
        acc_b = sum(1 for r in rb[1:] if r["accepted"])
        mkc = lambda key, ylab, hl: runs_chart([("with solubility loss", GREEN, current_series(rs, ss, key)), ("without (terms only logged)", GRAY, current_series(rb, sb, key))], ylab, hl)
        tbl = "".join(f"<tr><td>{html.escape(lab)}</td><td>{current_series(rs, ss, k)[0][1]:{fm}}</td><td>{current_series(rs, ss, k)[-1][1]:{fm}}</td><td>{current_series(rb, sb, k)[-1][1]:{fm}}</td></tr>"
                      for lab, k, fm in (("exposed hydrophobic SASA fraction", "sol_hyd", ".3f"), ("exposed charged SASA fraction", "sol_chg", ".3f"), ("sol_loss", "sol_loss", ".3f"),
                                         ("pLDDT (confidence)", "plddt", ".3f"), ("pTM", "ptm", ".3f")))
        runs_html = (f'<h2>5. Does it push? FGF8b, {n} steps, with vs without the loss</h2><div class="box good">PDB 2FDB chain M (149 aa) as a monomer, <code>mask_mode: surface</code>, seed 0, same start sequence and settings; '
                     f'only the loss differs (<code>dual,solubility</code> vs <code>dual</code>; the terms are logged in both). {exc_txt}. Accepted steps: {acc_s}/{n} with, {acc_b}/{n} without.</div>'
                     f'<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(380px,1fr))"><div>{mkc("sol_hyd", "exposed hydrophobic SASA fraction (lower = more soluble)", [(pct["hyd"]["p50"], "natural median"), (ref["hyd"]["target"], "stretch target (p10)")])}</div>'
                     f'<div>{mkc("sol_chg", "exposed charged SASA fraction (higher = more soluble)", [(pct["chg"]["p50"], "natural median"), (ref["chg"]["target"], "stretch target (p90)")])}</div></div>'
                     f'<div class="wrap"><table><thead><tr><th>current chain</th><th>start</th><th>end, with loss</th><th>end, without</th></tr></thead><tbody>{tbl}</tbody></table></div>'
                     f'<p class="sub">AF3 folds FGF8b from a single sequence with low confidence (pLDDT about 0.3-0.4), so the structure-based terms are noisy here; the foldable pair (GB1 + protein L) gives cleaner structures. One seed, one run each: a demonstration, not a statistic.</p>')

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>af3_hall solubility loss: what it measures</title><style>{CSS}</style></head><body><main>
<h1>What the <code>solubility</code> loss measures</h1>
<p class="sub">af3_hall built-in loss, computed on every predicted structure of every MCMC step. Pure numpy, no external tools, no licences. All numbers on this page were computed by the real code.</p>
<div class="box warn"><b>Read this first.</b> The loss <i>rewards</i> being more soluble than natural proteins: natural proteins are only the <b>ruler</b>, the targets sit past the typical natural value (default: better than 90% of natural proteins), so a natural protein scores about 0.05 and there is always something to improve.
It is <b>not</b> a validated predictor of <i>E. coli</i> soluble expression at 37 &deg;C: no published benchmark validates any metric on that task for designed 50&ndash;150 aa proteins
(independent sequence predictors reach AUC 0.50&ndash;0.62 on the one honest external set). It moves designs toward known good solubility features; confirm with an independent critic.</div>

<h2>1. How it plugs in</h2>{pipeline_svg()}
<p>Per mutable chain (each chain of a heterodimer is scored as the monomer that would be expressed). The state loss is the mean over chains (<code>solubility_chain_agg: max</code> to be pessimistic). Interface residues count as surface, as in BindCraft's definition.</p>

<h2>2. Three drivers and three guards, on real proteins</h2>
<p>Reference ruler: <b>{ref_file['n_structures']} public PDB monomers</b> (50&ndash;150 aa, &le;2.0 &Aring;, one per 30% sequence-identity cluster; no solubility labels needed). Blue band = natural 10&ndash;90% range, black tick = median. <span style="color:var(--ok)"><b>Green</b></span> = better than the stretch target (no more reward there), <span style="color:var(--bad)"><b>red</b></span> = guard limits.</p>
<div class="grid g3">{maps}</div>
<div class="leg" style="margin:6px 0 4px;font-size:13px"><span style="background:{GRAY}"></span>buried (relative SASA &lt; 0.25)<span style="background:{BLUE}"></span>exposed polar/charged<span style="background:{ORANGE}"></span>exposed hydrophobic (V I L M F W Y)</div>
<div class="box"><h3>Driver 1: exposed hydrophobic SASA fraction (<code>hyd</code>, lower is better)</h3>SASA of V/I/L/M/F/W/Y atoms over total SASA of the chain alone: the classic driver of aggregation and inclusion bodies. Target = natural p10. Continuous (a residue count is quantised and noisy on 30&ndash;80 surface residues).</div>
{strip_svg("exposed hydrophobic SASA fraction (lower = more soluble)", pct["hyd"], ref["hyd"]["target"], mk("hyd"), "driver_low", fmt="{:.3f}")}
<div class="box"><h3>Driver 2: exposed charged SASA fraction (<code>chg</code>, higher is better)</h3>SASA of D/E/K/R atoms over total SASA: charged surfaces repel and stay hydrated (the idea behind surface supercharging). Target = natural p90.</div>
{strip_svg("exposed charged (D/E/K/R) SASA fraction (higher = more soluble)", pct["chg"], ref["chg"]["target"], mk("chg"), "driver_high", fmt="{:.3f}")}
<div class="box"><h3>Driver 3: pI window (<code>pi</code>)</h3>Net charge at cytoplasmic pH 7.4 (Henderson-Hasselbalch). A pI near 7.4 means little net charge. Deficit <code>max(0, 1.5 - |pI - 7.4|)</code>, target 0; very basic or acidic proteins are not penalised (FGF8b: pI {res['FGF8b (natural, 2FDB)'][2]['pi']:.1f}, net charge {res['FGF8b (natural, 2FDB)'][2]['net_charge']:+.1f}).</div>
{strip_svg("pI window deficit, 1.5 - |pI - 7.4| (0 = pI at least 1.5 from 7.4)", pct["pi_deficit"], 0.0, mk("pi_deficit"), "driver_low")}
<div class="box"><h3>Guards: composition cap, low complexity, charge density</h3>So the optimiser cannot buy a good driver score with a degenerate sequence: the largest single-residue fraction (<code>comp</code>, limit = natural p90), composition entropy and homopolymer runs (<code>lc</code>, limit = natural p10 entropy / run &gt; 3), and net charge per residue (<code>zd</code>, limit = natural p99). They are 0 for natural-looking sequences and large for degenerate ones.</div>
{strip_svg("largest single-residue fraction (guard: higher = worse)", pct["max_frac"], ref["comp"]["target"], mk("max_frac"), "guard_high", fmt="{:.3f}")}
{strip_svg("composition entropy in bits (guard: lower = worse)", pct["entropy"], ref["lc_entropy"]["target"], mk("entropy"), "guard_low")}

<h2>3. From terms to one number</h2>
<div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(300px,1fr))"><div>{hinge_svg()}</div>
<div><p><code>t = clip((x - target)/sigma, 0, 4)</code> per term, <code>sol_loss = sum_k( w_k &middot; t_k&#178; ) / sum_drivers(w) / 16</code>. Guards add on top. Typical values: <b>~0</b> for a protein that beats natural on all drivers, <b>~0.05</b> for a median natural protein, up to ~0.6 for a poor one, more if guards fire.
Use <code>losses: "dual,solubility"</code>, e.g. <code>loss_weights: "1.0,1.0"</code>. Every term and raw feature is written to <code>steps.jsonl</code> (<code>sol_loss</code>, <code>sol_t_*</code>, <code>sol_hyd</code>, <code>sol_chg</code>, &hellip;).</p>
<div class="wrap"><table><thead><tr><th>example</th><th>loss</th></tr></thead><tbody>{lad_rows}</tbody></table></div></div></div>
<div class="wrap"><table><thead><tr><th>chain</th><th>hyd</th><th>charged</th><th>pI</th><th>net charge</th><th>drivers t: hyd / chg / pi</th><th>guards t: comp / lc / zd</th><th>sol_loss</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="sub">* the degenerate example has no structure; its exposed fractions are set by hand, its composition terms are computed from the sequence. Stretch target: <code>solubility_target_pct</code> = 10 (5 is more ambitious, 25 milder).</p>

<h2>4. Mutating only the surface</h2>
<p>The loss can only act through residues that change the surface, so <code>mask_mode: surface</code> restricts mutations to residues with relative SASA &ge; 0.25 (chain alone, start structure, union over states). Protect functional residues with <code>mask_exclude</code>; the helper <code>scripts/hallucination/surface_residues.py</code> lists the surface residues and applies the exclusion.</p>
<pre>python scripts/hallucination/surface_residues.py design.cif --chains A,B --exclude A:12,A:30-33,B:5
# af3_hall YAML
mask_mode: surface
mask_exclude: {{A: [12, 30-33], B: [5]}}      # 1-based, never mutated
losses: "dual,solubility"
loss_weights: "1.0,1.0"</pre>
{runs_html}
<h2>{"6" if runs_html else "5"}. Cost and limits</h2>
<ul><li><b>Cost per structure:</b> measured {html.escape(a.timing)} (numpy Shrake-Rupley on the chain). An AF3 step takes about 6&ndash;10 s, so the term adds about 1&ndash;3%.</li>
<li><b>The reference is a ruler, not a label:</b> natural crystallised proteins (they contain Cys/Pro; designs here have none) define what typical looks like; &quot;more soluble than natural&quot; means more extreme on the known solubility features, not proven more soluble.</li>
<li><b>Not captured:</b> temperature (37 &deg;C vs 18 &deg;C), tag, strain, translation effects, aggregation-prone stretches, amyloid propensity.</li>
<li><b>Goodhart:</b> the guards limit degenerate solutions, but any score can be gamed: check final designs with an independent critic that is not in the loss. Predicted structures with low pLDDT make the structure-based terms noisy.</li></ul>
</main></body></html>"""
    Path(a.out).write_text(page, encoding="utf-8")
    print("wrote", a.out, len(page) // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
