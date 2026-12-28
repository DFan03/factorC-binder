"""Synthetic tests for scripts/design/sweep_tables.py."""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
st = pytest.importorskip("sweep_tables")


def test_parse_id():
    assert st.parse_id("s0_binder_15_T0.1_s3") == ("s0_binder_15", "T0.1")
    with pytest.raises(ValueError):
        st.parse_id("s0_binder_15_s3")


def test_composition():
    c = st.composition(["AAAG", "AAAG", "KLMN"])
    assert c["top_residue"] == "A" and c["frac_ala"] == pytest.approx(6 / 12) and c["unique_frac"] == pytest.approx(2 / 3)


def test_merge_renames_and_rejects_cp(tmp_path):
    def mk(name, seq):
        p = tmp_path / name
        p.write_text("design_id\tsequence\nd_s1\t" + seq + "\n")
        return str(p)
    out = tmp_path / "m.tsv"
    assert st.merge(str(out), [f"T0.1={mk('a', 'AAK')}", f"T0.2={mk('b', 'GGK')}"]) == 2
    assert [r["design_id"] for r in csv.DictReader(open(out), delimiter="\t")] == ["d_T0.1_s1", "d_T0.2_s1"]
    with pytest.raises(ValueError):
        st.merge(str(out), [f"T0.1={mk('c', 'APK')}"])


def test_summary(tmp_path):
    cols = ["design_id", "sequence", "cp_count", *st.METRICS, *st.FLAGS]
    mk = lambda i, s, v, f: dict(zip(cols, [i, s, 0, *[v] * 5, *[f] * 5]))
    t = tmp_path / "t.tsv"
    rows = [mk("d_T0.1_s1", "AAK", 0.5, 0), mk("d_T0.1_s2", "AAL", 0.7, 1), mk("d_T0.5_s1", "GKL", 0.2, 0)]
    with open(t, "w") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t"); w.writeheader(); w.writerows(rows)
    res = st.summary(str(t), str(tmp_path / "s.tsv"), str(tmp_path / "sd.tsv"))
    assert [r["setting"] for r in res] == ["T0.1", "T0.5"]
    assert res[0]["n"] == 2 and res[0]["iptm_max"] == 0.7 and res[0]["n_bind_pass"] == 1
