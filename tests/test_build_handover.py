"""Tests for scripts/handover/build_handover.py (combined designs + controls). Needs biopython, openpyxl, pyyaml.
Controls come from a stand-in written to tmp_path (derived from picks.tsv), so the tests do not depend on the real controls.tsv state."""
import csv
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "handover"))
bh = pytest.importorskip("build_handover")
openpyxl = pytest.importorskip("openpyxl")
yaml = pytest.importorskip("yaml")

from batch import load_config  # noqa: E402

CFG = {k: v for k, v in load_config().items() if k not in ("keep_list", "force_controls")}   # tests use the full 46 picks unless they set keep_list
BID = CFG["batch_id"]
PICKS = list(csv.DictReader(open(ROOT / CFG["picks"]), delimiter="\t"))
FOLD_WEAK = {PICKS[3]["name"], PICKS[10]["name"]}


def _controls(tmp_path, drop_col=None, skip=None):
    cols = bh.CONTROL_COLS + ["extra"]
    cols = [c for c in cols if c != drop_col]
    p = tmp_path / "controls.tsv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for i, pk in enumerate(PICKS):
            if pk["name"] == skip:
                continue
            st = "fold_weak" if pk["name"] in FOLD_WEAK else "ok_relaxed_omit" if i % 7 == 0 else "ok"
            w.writerow({"name": pk["name"] + "-ctl", "parent_name": pk["name"], "sequence": "ACDEFGHIKLMNQRSTVWY" * 4 + "AAKE"[: i % 4],
                        "status": st, "rmsd_to_parent_relaxed": 1.0 + i / 100, "extra": "x"})
    return p


@pytest.fixture
def cfg(tmp_path):
    return dict(CFG, controls=str(_controls(tmp_path)))


def test_mw_known_peptide():
    mw, pi = bh.mw_pi("GGGGG")                       # pentaglycine: 5*57.0519 + 18.0153 = 303.27 Da
    assert mw == pytest.approx(0.30327, abs=0.001)
    assert 5.0 < pi < 7.5
    assert bh.mw_pi("KKKKKK")[1] > 9.5 and bh.mw_pi("DDDDDD")[1] < 4.5


def test_rows_order_na_and_fold_weak(cfg):
    rows = bh.load_rows(cfg)
    assert len(rows) == len(PICKS) * 2 - len(FOLD_WEAK)
    names = [r["name"] for r in rows]
    for pk in PICKS:                                  # control directly after its parent, none for fold_weak
        i = names.index(pk["name"])
        nxt = names[i + 1] if i + 1 < len(names) else None
        assert (nxt == pk["name"] + "-ctl") == (pk["name"] not in FOLD_WEAK)
    des = [r for r in rows if not r["name"].endswith("-ctl")]
    ctl = [r for r in rows if r["name"].endswith("-ctl")]
    assert all(0 <= r["glycan_block_score"] <= 1 and r["interface_energy"] < 0 and 0 < r["plddt"] <= 100 for r in des)
    assert all(r[c] == "N/A" for r in ctl for c in bh.NA_COLS)
    assert all(r["length_aa"] > 0 and r["mw_kda"] > 0 and r["rmsd_ca"] >= 1.0 for r in ctl)


@pytest.mark.parametrize("lang,header", [("en", ("name", "sequence")), ("zh", ("名称", "序列"))])
def test_xlsx_two_columns(tmp_path, cfg, lang, header):
    rows = bh.load_rows(cfg)
    path = tmp_path / "x.xlsx"
    bh.write_xlsx(rows, lang, path, BID)
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    assert wb.sheetnames == [BID] and ws.max_column == 2
    data = list(ws.iter_rows(values_only=True))
    assert tuple(data[0]) == header and [tuple(r) for r in data[1:]] == [(r["name"], r["sequence"]) for r in rows]


def test_metrics_tsv(tmp_path, cfg):
    rows = bh.load_rows(cfg)
    bh.write_metrics(rows, tmp_path / "m.tsv")
    lines = [l.split("\t") for l in (tmp_path / "m.tsv").read_text().splitlines()]
    assert lines[0] == bh.METRIC_COLS and len(lines) == len(rows) + 1
    ctl = next(l for l in lines if l[0].endswith("-ctl"))
    assert ctl[4:7] == ["N/A"] * 3 and ctl[8:] == ["N/A", "N/A"] and re.fullmatch(r"\d+\.\d{4}", ctl[7])
    d = lines[1]
    assert re.fullmatch(r"\d\.\d{2}", d[9]) and len(d) == 10
    readme_txt = (tmp_path / "m.README.txt").read_text()
    assert "rmsd_to_parent_relaxed" in readme_txt
    assert "His6 + linker tag intact" in readme_txt and "no tag, no modification" not in readme_txt


def test_controls_missing_column_clear_error(tmp_path):
    with pytest.raises(ValueError, match="missing required columns.*rmsd_to_parent_relaxed"):
        bh.load_rows(dict(CFG, controls=str(_controls(tmp_path, drop_col="rmsd_to_parent_relaxed"))))


def test_controls_incomplete_clear_error(tmp_path):
    with pytest.raises(ValueError, match="no '-ctl' row"):
        bh.load_rows(dict(CFG, controls=str(_controls(tmp_path, skip=PICKS[0]["name"]))))


def test_batch_convention():
    assert re.fullmatch(r"[A-Za-z0-9]+-B\d{2}_\d{4}-\d{2}-\d{2}", BID)
    for k in ("out_dir", "master_cols", "glycan_score"):
        assert BID in CFG[k]


def test_keep_list_and_force_controls(tmp_path, cfg):
    keep = [PICKS[3]["name"], PICKS[5]["name"], PICKS[10]["name"]]      # two fold_weak + one normal
    kf = tmp_path / "keep.txt"
    kf.write_text("# comment\n" + "\n".join(keep) + "\n")
    c = dict(cfg, keep_list=str(kf))
    names = [r["name"] for r in bh.load_rows(c)]
    assert names == [keep[0], keep[1], keep[1] + "-ctl", keep[2]]       # fold_weak: no control
    c["force_controls"] = [keep[0], keep[2]]
    names = [r["name"] for r in bh.load_rows(c)]
    assert names == [keep[0], keep[0] + "-ctl", keep[1], keep[1] + "-ctl", keep[2], keep[2] + "-ctl"]


def test_keep_list_unknown_or_duplicate(tmp_path, cfg):
    for text in ("NOPE-Z\n", f"{PICKS[0]['name']}\n{PICKS[0]['name']}\n"):
        kf = tmp_path / "k.txt"
        kf.write_text(text)
        with pytest.raises(ValueError, match="keep_list"):
            bh.load_rows(dict(cfg, keep_list=str(kf)))
