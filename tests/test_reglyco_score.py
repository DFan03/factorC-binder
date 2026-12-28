"""Tests for scripts/design/reglyco_score.py pure functions (stdlib only) + a fake reglyco binary for the run wrapper."""
import json
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
import reglyco_score as rs  # noqa: E402


def atom(chain, resi, x, name="CA", rec="ATOM", el="C", resn="ALA"):
    return f"{rec:<6}{1:5d} {name:<4} {resn:<3} {chain}{resi:4d}    {x:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00          {el:>2}"


def test_split_and_renumber():
    lines = [atom("A", 1, 0), atom("A", 63, 1), atom("B", 1, 2)]
    t, b = rs.split_chains(lines, "A", "B")
    assert len(t) == 2 and len(b) == 1
    r = rs.renumber(t, 573)
    assert [int(x[22:26]) for x in r] == [574, 636]
    assert r[0][:22] == t[0][:22] and r[0][26:] == t[0][26:]
    with pytest.raises(ValueError):
        rs.split_chains(lines + [atom("C", 1, 0)], "A", "B")
    with pytest.raises(ValueError):
        rs.renumber(t, 10000)


def test_translate_centroid():
    ls = [atom("B", 1, 0), atom("B", 1, 4)]
    assert rs.centroid(ls) == (2.0, 0.0, 0.0)
    moved = rs.translate(ls, (10.0, 1.0, -2.0))
    assert rs.centroid(moved) == (12.0, 1.0, -2.0)
    with pytest.raises(ValueError):
        rs.centroid([])


def test_score():
    assert rs.score(0.0, 0.5) == 1.0
    assert rs.score(0.5, 0.5) == 0.0
    assert rs.score(0.25, 0.5) == 0.5
    with pytest.raises(ValueError):
        rs.score(0.1, 0.0)


def test_glycan_heavy_atoms(tmp_path):
    p = tmp_path / "e.pdb"
    p.write_text("\n".join([atom("A", 1, 0), atom("B", 1, 1, "C1", "HETATM"), atom("B", 1, 2, "H1", "HETATM", "H")]) + "\n")
    assert len(rs.glycan_heavy_atoms(p)) == 1


FAKE = '''#!/usr/bin/env python3
import sys, json, pathlib
a = sys.argv; out = pathlib.Path(a[a.index("--output") + 1]); pdb = pathlib.Path(a[a.index("--protein") + 1]).read_text()
out.mkdir(parents=True, exist_ok=True)
if " B " in pdb.replace("ALA B", " B "):
    sys.stderr.write("Error: could not generate the requested ensemble: requested 5 frame(s), returned 0\\n"); sys.exit(1)
line = "HETATM%5d %-4s NAG B%4d    %8.3f%8.3f%8.3f  1.00  0.00           C" % (1, "C1", 1, 3.0, 0.0, 0.0)
l2 = line.replace("NAG B   1", "NAG B   2")
(out / "ensemble.pdb").write_text("MODEL        1\\n" + line + "\\n" + l2 + "\\nENDMDL\\nMODEL        2\\n" + line.replace("   3.000", "  30.000") + "\\n" + l2 + "\\nENDMDL\\n")
json.dump({"diagnostics": {"acceptance_rate": 0.5, "attempts": 100, "returned_frames": 5, "requested_frames": 5, "fallback_used": False}}, open(out / "ensemble.json", "w"))
'''


def test_run_reglyco_fake(tmp_path):
    exe = tmp_path / "fake"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    pa, pb = tmp_path / "a.pdb", tmp_path / "ab.pdb"
    rs.write_pdb(pa, [atom("A", 1, 0)])
    rs.write_pdb(pb, [atom("A", 1, 0), atom("B", 1, 5)])
    kw = dict(binary=str(exe), site="A:1", glycan="X", frames=5, seed=1, threads=1, cache=tmp_path)
    assert rs.run_reglyco(pdb=pa, out=tmp_path / "o1", **kw)["acceptance_rate"] == 0.5
    r = rs.run_reglyco(pdb=pb, out=tmp_path / "o2", **kw)
    assert r["returned_frames"] == 0 and r["acceptance_rate"] == 0.0


def test_main_end_to_end(tmp_path):
    exe = tmp_path / "fake"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    pdb = tmp_path / "c.pdb"
    pdb.write_text("\n".join([atom("A", 1, 0), atom("B", 1, 5)]) + "\n")
    out = tmp_path / "r.tsv"
    argv = ["--complex", f"c1={pdb}", "--glycan", "g=X", "--site", "A:574", "--target-offset", "573", "--frames", "5",
            "--reglyco", str(exe), "--cache", str(tmp_path), "--workdir", str(tmp_path / "w"), "--out", str(out), "--jobs", "1"]
    assert rs.main(argv) == 0
    rows = out.read_text().splitlines()
    assert len(rows) == 2 and "\t1.0\t" in rows[1]  # blocked -> score 1.0
    assert rs.main(argv + ["--control", "far"]) == 0


def test_distances(tmp_path):
    p = tmp_path / "e.pdb"
    h = lambda x: atom("B", 1, x, "C1", "HETATM")  # noqa: E731
    p.write_text("\n".join(["MODEL        1", h(0), h(10), "ENDMDL", "MODEL        2", h(20), "ENDMDL"]) + "\n")
    fr = rs.models_heavy_xyz(p)
    assert [len(f) for f in fr] == [2, 1]
    md = rs.min_distances(fr, [atom("C", 1, 1.5), atom("C", 1, 50)])
    assert np.allclose(md, [1.5, 18.5])
    d = rs.distance_summary(np.array([1.0, 2.5, 5.0, 9.0]))
    assert d["frac_lt1.7"] == 0.25 and d["frac_lt3"] == 0.5 and d["median_mind"] == 3.75 and d["n_conf"] == 4


def test_resume(tmp_path):
    exe = tmp_path / "fake"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    pdb = tmp_path / "c.pdb"
    pdb.write_text("\n".join([atom("A", 1, 0), atom("B", 1, 5)]) + "\n")
    out = tmp_path / "r.tsv"
    argv = ["--complex", f"c1={pdb}", "--glycan", "g=X", "--site", "A:1", "--frames", "5", "--reglyco", str(exe),
            "--cache", str(tmp_path), "--workdir", str(tmp_path / "w"), "--out", str(out), "--jobs", "1"]
    rs.main(argv)
    rs.main(argv)
    assert len(out.read_text().splitlines()) == 2  # second call skipped the finished unit


def test_table():
    import reglyco_table as rt
    rows = [{"complex": "BB01-A", "glycan": g, "seed": str(s), "frac_lt3": str(v), "frac_lt1.7": "0", "median_mind": "2",
             "score": "1", "acc_without": "0.5", "v2_frac17": "0.2", "v2_n3": "5", "v2_median_mind": "1"} for g, v in (("main", 0.5), ("hm", 1.0)) for s in (1, 2)]
    head, out = rt.summarize(rows, "main")
    assert head[:3] == ["name", "glycan_block_score", "glycan_block_score_v2"] and out[0][:3] == ["BB01-A", 0.5, 0.2]
    with pytest.raises(ValueError):
        rt.summarize(rows, "nope")


def test_continuous_metrics(tmp_path):
    p = tmp_path / "e.pdb"
    res = lambda r, x: atom("B", r, x, "C1", "HETATM")  # noqa: E731
    p.write_text("\n".join(["MODEL        1", res(1, 0), res(2, 10), res(2, 12), "ENDMDL", "MODEL        2", res(1, 0), res(2, 20), res(2, 30), "ENDMDL"]) + "\n")
    fr = rs.models_heavy_xyz(p, skip_first_sugar=True)
    assert [len(f) for f in fr] == [2, 2]
    m = rs.continuous_metrics(fr, [atom("C", 1, 11.0), atom("C", 1, 11.5)])  # model1 atoms at 1.0/0.5 (<1.7), model2 far
    assert m["v2_frac17"] == 0.5 and m["v2_n3"] == 1.0 and m["v2_median_mind"] == (0.5 + 8.5) / 2


def _make_target_lines(seq, start=1):
    aa1to3 = {"A": "ALA", "C": "CYS", "T": "THR", "N": "ASN", "G": "GLY"}
    return [atom("A", i, 0.0, resn=aa1to3[a]) for i, a in enumerate(seq, start)]


def test_auto_uniprot_624_offset():
    # 63-aa (1..63, N at 51 -> +573), arm1 86-aa (1..86, N at 60 -> +564), arm2 215-aa (1..215, N at 189 -> +435)
    t63 = _make_target_lines("A" * 47 + "CTTNGT" + "A" * 10, start=1)
    t86 = _make_target_lines("A" * 56 + "CTTNGT" + "A" * 24, start=1)
    t215 = _make_target_lines("A" * 185 + "CTTNGT" + "A" * 24, start=1)
    t_uniprot = _make_target_lines("A" * 56 + "CTTNGT" + "A" * 24, start=565)
    assert rs.auto_uniprot_624_offset(t63) == 573
    assert rs.auto_uniprot_624_offset(t86) == 564
    assert rs.auto_uniprot_624_offset(t215) == 435
    assert rs.auto_uniprot_624_offset(t_uniprot) == 0
    for lines in (t63, t86, t215, t_uniprot):
        ren = rs.renumber(lines, rs.auto_uniprot_624_offset(lines))
        n_res = [ln for ln in ren if int(ln[22:26]) == 624]
        assert len(n_res) == 1 and n_res[0][17:20].strip() == "ASN"
    with pytest.raises(ValueError, match="CTTNGT"):
        rs.auto_uniprot_624_offset(_make_target_lines("A" * 63))


def test_main_auto_uniprot_624_mixed_lengths(tmp_path):
    exe = tmp_path / "fake"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    p63 = tmp_path / "c63.pdb"
    p86 = tmp_path / "c86.pdb"
    p63.write_text("\n".join(_make_target_lines("A" * 47 + "CTTNGT" + "A" * 10) + [atom("B", 1, 5)]) + "\n")
    p86.write_text("\n".join(_make_target_lines("A" * 56 + "CTTNGT" + "A" * 24) + [atom("B", 1, 5)]) + "\n")
    out = tmp_path / "r.tsv"
    wd = tmp_path / "w"
    argv = ["--complex", f"c63={p63}", "--complex", f"c86={p86}", "--glycan", "g=X", "--site", "A:624",
            "--target-offset", "999", "--auto-uniprot-624", "--frames", "5", "--reglyco", str(exe),
            "--cache", str(tmp_path), "--workdir", str(wd), "--out", str(out), "--jobs", "1"]
    assert rs.main(argv) == 0
    assert len(out.read_text().splitlines()) == 3
    for cid in ("c63", "c86"):
        tgt_pdb = (wd / cid / "g_s1_none" / "target_only.pdb").read_text().splitlines()
        n624 = [ln for ln in tgt_pdb if ln.startswith("ATOM") and int(ln[22:26]) == 624]
        assert len(n624) == 1 and n624[0][17:20].strip() == "ASN"
