"""make_pdf.py --lang en|zh: markdown text + combined metrics TSV -> A4 HTML -> PDF (headless Chrome).

Inputs (repo-relative, overridable with --text/--tsv/--out-dir):
  docs/handover/text/handover_<lang>.md  (contains {{METRICS_TABLE}}; {{BATCH}} -> 'Batch N624-B01 · 2026-11-23' / ZH '批次 ...')
  docs/handover/<batch_id>/<batch_id>_metrics.tsv
Outputs: docs/handover/<batch_id>/<batch_id>_handover_<LANG>.html and .pdf
Batch id/date come from configs/handover_sets.yaml.
Deterministic; no timestamps (Chrome header/footer disabled, page numbers via CSS @page).
Run with a Python that has `markdown` (Mac: /opt/anaconda3/bin/python3).
"""
import argparse
import csv
import html
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

from batch import ROOT, batch_line, load_config

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PLACEHOLDER = "{{METRICS_TABLE}}"
BATCH_PLACEHOLDER = "{{BATCH}}"
HEADERS = {
    "en": ["Name", "Length (aa)", "MW (kDa)", "pI", "pLDDT", "ipTM", "ipSAE",
           "RMSD (A)", "Interface energy", "Glycan block score"],
    "zh": ["名称", "长度 (aa)", "分子量 (kDa)", "pI", "pLDDT", "ipTM", "ipSAE",
           "RMSD (Å)", "界面能量", "糖链遮挡评分"],
}
TSV_COLS = ["name", "length_aa", "mw_kda", "pi", "plddt", "iptm", "ipsae",
            "rmsd_ca", "interface_energy", "glycan_block_score"]
FONTS = {
    "en": "Georgia, 'Times New Roman', serif",
    "zh": "'PingFang SC', 'Heiti SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif",
}
CSS = """
@page{size:A4;margin:16mm 14mm 18mm 14mm;@bottom-center{content:counter(page) " / " counter(pages);font-size:8pt;color:#666}}
body{font-family:%s;font-size:10.5pt;line-height:1.5;color:#111}
h1{font-size:17pt}h2{font-size:13pt;margin-top:16px}h3{font-size:11.5pt}
code{font-family:Menlo,monospace;font-size:9pt}
table{border-collapse:collapse;width:100%%;margin:8px 0}
th,td{border:1px solid #999;padding:2px 4px;text-align:left}
thead{display:table-header-group}tr{break-inside:avoid}
tbody tr.ctl{background:#f0f0f0;color:#333}
table.metrics ~ p{font-size:8.5pt;line-height:1.35;margin:2px 0}
th{background:#d8dde6}
table.metrics{font-size:7.5pt;table-layout:auto}
table.metrics td,table.metrics th{text-align:center;word-break:break-all}
table.metrics td:first-child,table.metrics th:first-child{text-align:left}
"""


def read_tsv(path: Path) -> list[list[str]]:
    """Return data rows (TSV columns in TSV_COLS order); header row is validated, not returned."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    header, body = rows[0], [r for r in rows[1:] if any(c.strip() for c in r)]
    missing = [c for c in TSV_COLS if c not in header]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    idx = [header.index(c) for c in TSV_COLS]
    return [[r[i].strip() for i in idx] for r in body]


def metrics_table_html(rows: list[list[str]], lang: str) -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in HEADERS[lang])
    body = "\n".join(("<tr class=\"ctl\">" if r[0].endswith("-ctl") else "<tr>") + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="metrics"><thead><tr>{head}</tr></thead><tbody>\n{body}\n</tbody></table>'


def render_html(md_text: str, rows: list[list[str]], lang: str, batch: str = "") -> str:
    if PLACEHOLDER not in md_text:
        raise ValueError(f"{PLACEHOLDER} not found in markdown")
    md_text = md_text.replace(BATCH_PLACEHOLDER, batch)
    # Swap in a token that survives markdown, then substitute the raw HTML table.
    token = "METRICSTABLEPLACEHOLDER"
    body = markdown.markdown(md_text.replace(PLACEHOLDER, token), extensions=["tables", "fenced_code"])
    body = body.replace(f"<p>{token}</p>", metrics_table_html(rows, lang)).replace(token, metrics_table_html(rows, lang))
    return (f'<!doctype html><html lang="{"zh-CN" if lang == "zh" else "en"}"><head><meta charset="utf-8">'
            f"<title>{html.escape(batch)}</title><style>{CSS % FONTS[lang]}</style></head><body>{body}</body></html>")


def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        cmd = [CHROME, "--headless", "--disable-gpu", f"--user-data-dir={td}/profile",
               f"--print-to-pdf={pdf_path}", "--no-pdf-header-footer", html_path.as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lang", choices=["en", "zh"], required=True)
    ap.add_argument("--text", type=Path)
    ap.add_argument("--tsv", type=Path)
    ap.add_argument("--out-dir", type=Path)
    a = ap.parse_args(argv)
    cfg = load_config()
    bid = cfg["batch_id"]
    text = a.text or ROOT / f"docs/handover/text/handover_{a.lang}.md"
    tsv = a.tsv or ROOT / f"docs/handover/{bid}/{bid}_metrics.tsv"
    out = a.out_dir or ROOT / f"docs/handover/{bid}"
    for p in (text, tsv):
        if not p.exists():
            logging.error("missing input: %s", p)
            return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ %(message)s")
    rows = read_tsv(tsv)
    stem = out / f"{bid}_handover_{a.lang.upper()}"
    out.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".html").write_text(render_html(text.read_text(encoding="utf-8"), rows, a.lang, batch_line(cfg, a.lang)), encoding="utf-8")
    html_to_pdf(stem.with_suffix(".html"), stem.with_suffix(".pdf"))
    logging.info("wrote %s (.html/.pdf), %d metric rows", stem, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
