import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
import comp_bias_tables as t  # noqa: E402


def _tsv(p, seqs):
    p.write_text("arm\tdesign_id\tlength\tsequence\tdesign_struct\n" + "".join(f"R\td_s{i}\t{len(s)}\t{s}\tx.pdb\n" for i, s in enumerate(seqs, 1)))


def test_composition():
    c = t.composition(["AAAA", "AEKL"])
    assert c["ala_frac"] == pytest.approx(5 / 8) and c["top_res_frac"] == pytest.approx(0.625) and c["unique_frac"] == 1.0
    assert t.composition(["AA", "AA"])["unique_frac"] == 0.5


def test_merge_prefix_and_cp_fail(tmp_path):
    _tsv(tmp_path / "a.tsv", ["AEK"]); _tsv(tmp_path / "b.tsv", ["AEK"])
    rows = t.merge(tmp_path / "o.tsv", {"ctl": tmp_path / "a.tsv", "a05": tmp_path / "b.tsv"})
    assert [r["design_id"] for r in rows] == ["ctl__d_s1", "a05__d_s1"]
    _tsv(tmp_path / "c.tsv", ["AEP"])
    with pytest.raises(ValueError):
        t.merge(tmp_path / "o2.tsv", {"x": tmp_path / "c.tsv"})


def test_summarize():
    base = dict(cp_count=0, iptm=0.3, ptm=0.5, plddt_binder=60.0, rmsd_binder_ca=20.0, ipsae=0.0, **{c: 0 for c in t.COUNTS})
    rows = [dict(base, setting="s", sequence="AAEK"), dict(base, setting="s", sequence="AEKL", iptm=0.5, rmsd_binder_ca=2.0, bind_pass=1)]
    s = t.summarize(rows)[0]
    assert s["n_seq"] == 2 and s["iptm_median"] == pytest.approx(0.4) and s["iptm_max"] == 0.5 and s["rmsd_binder_ca_min"] == 2.0 and s["bind_pass"] == 1
