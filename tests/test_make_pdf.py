import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "handover"))
import make_pdf  # noqa: E402
from batch import batch_line, load_config  # noqa: E402

COLS = "\t".join(make_pdf.TSV_COLS)


def _tsv(tmp_path, n):
    rows = [COLS] + [f"d{i}\t{100+i}\t11.5\t6.1\t90.1\t0.8\t0.7\t1.2\t-30.5\t0.25" for i in range(n)]
    p = tmp_path / "m.tsv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_placeholder_replaced_and_row_count(tmp_path):
    rows = make_pdf.read_tsv(_tsv(tmp_path, 7))
    for lang in ("en", "zh"):
        out = make_pdf.render_html("# T\n\ntext\n\n{{METRICS_TABLE}}\n\nend\n", rows, lang)
        assert "{{METRICS_TABLE}}" not in out
        assert out.count("<tr>") == 7 + 1  # data rows + header
        assert make_pdf.HEADERS[lang][-1] in out and len(make_pdf.HEADERS[lang]) == len(make_pdf.TSV_COLS)
        assert make_pdf.HEADERS[lang][-1] in out


def test_missing_placeholder_raises():
    import pytest
    with pytest.raises(ValueError):
        make_pdf.render_html("no placeholder", [], "en")


def test_batch_placeholder_filled():
    cfg = load_config()
    batch_label = cfg["batch_id"].split("_")[0]
    en, zh = batch_line(cfg, "en"), batch_line(cfg, "zh")
    assert en.startswith(f"Batch {batch_label} · ") and zh.startswith(f"批次 {batch_label} · ")
    for lang, line in (("en", en), ("zh", zh)):
        out = make_pdf.render_html("**{{BATCH}}**\n\n# T\n\n{{METRICS_TABLE}}\n", [], lang, line)
        assert "{{BATCH}}" not in out and line in out


def test_ctl_rows_marked_and_na_kept(tmp_path):
    p = tmp_path / "m.tsv"
    p.write_text("\t".join(make_pdf.TSV_COLS) + "\nBB01-A\t90\t1\t5\t9\t.8\t.7\t2\t-7\t0.18\nBB01-A-ctl\t90\t1\t5\tN/A\tN/A\tN/A\t1.1\tN/A\tN/A\n")
    out = make_pdf.render_html("{{METRICS_TABLE}}", make_pdf.read_tsv(p), "en")
    assert out.count('<tr class="ctl">') == 1 and out.count("<td>N/A</td>") == 5
