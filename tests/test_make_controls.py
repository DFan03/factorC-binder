"""Synthetic tests for scripts/design/make_controls.py pure functions (stdlib only)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "design"))
mc = pytest.importorskip("make_controls")


def atom(ch, resi, name, x, resn="ALA"):
    return f"ATOM  {1:5d} {name:<4s} {resn:<3s} {ch}{resi:4d}    {x:8.3f}{0:8.3f}{0:8.3f}  1.00 30.00           C"


def test_interface_cutoff():
    lines = [atom("A", 1, "CA", 0.0), atom("B", 1, "CA", 4.9), atom("B", 2, "CA", 5.1), atom("B", 3, "CA", 3.0)]
    assert mc.interface_positions(mc.parse_atoms(lines)) == [1, 3]


def test_check_candidate():
    par = "AKLEG"
    assert mc.check_candidate(par, "DKLSG", [1, 4]) == []
    assert "C/P" in mc.check_candidate(par, "DKLPG", [1, 4])
    assert "interface position unchanged" in mc.check_candidate(par, "AKLSG", [1, 4])
    assert mc.check_candidate(par, "DKL", [1]) == ["length"]
    with pytest.raises(AssertionError):
        mc.check_candidate(par, "DKQSG", [1, 4])      # non-interface position 3 changed


def cand(**k):
    return dict(dict(sequence="X", parent_name="P", monomer_pLDDT=90.0, rmsd_to_parent_relaxed=1.0, **{"pass": "first"}), **k)


def test_fold_ok_and_status():
    good, weak_p, weak_r = cand(), cand(monomer_pLDDT=79.9), cand(rmsd_to_parent_relaxed=2.01)
    assert [mc.fold_ok(c) for c in (good, weak_p, weak_r)] == [True, False, False]
    assert mc.fold_ok(cand(monomer_pLDDT=80.0, rmsd_to_parent_relaxed=2.0))
    assert [mc.status_of(c) for c in (good, weak_p, cand(**{"pass": "second"}), cand(monomer_pLDDT=50.0, **{"pass": "second"}))] == \
        ["ok", "fold_weak", "ok_relaxed_omit", "fold_weak"]


def test_choose_order_and_distinct():
    best = mc.choose([cand(sequence="w", monomer_pLDDT=70.0), cand(sequence="a", monomer_pLDDT=85.0, rmsd_to_parent_relaxed=1.5),
                      cand(sequence="b", monomer_pLDDT=85.0, rmsd_to_parent_relaxed=0.9), cand(sequence="b", monomer_pLDDT=85.0, rmsd_to_parent_relaxed=0.9),
                      cand(sequence="h", monomer_pLDDT=95.0, rmsd_to_parent_relaxed=3.0)])
    assert [c["sequence"] for c in best] == ["b", "a"]                 # highest pLDDT then lowest RMSD among fold-ok; fold-fail never beats fold-ok
    best = mc.choose([cand(sequence="s", monomer_pLDDT=99.0, **{"pass": "second"}), cand(sequence="f", monomer_pLDDT=82.0), cand(sequence="x", monomer_pLDDT=60.0)])
    assert [c["sequence"] for c in best] == ["f", "s"]                 # first-pass fold-ok before second-pass fold-ok
    assert [c["sequence"] for c in mc.choose([cand(sequence="x", monomer_pLDDT=60.0), cand(sequence="y", monomer_pLDDT=65.0)])] == ["y", "x"]


def test_weak_picks_and_identity():
    cs = [cand(parent_name="A"), cand(parent_name="B", monomer_pLDDT=50.0)]
    assert mc.weak_picks(cs, ["A", "B", "C"]) == ["B", "C"]
    assert mc.identity("AKLEG", "ADLEG") == 0.8 and mc.identity("AKLEG", "ADLEG", [2, 3]) == 0.5


def test_forbid_sequon_flag():
    par = "AKLEGKL"
    assert mc.check_candidate(par, "ANITGKL", [2, 3, 4]) == []
    assert mc.check_candidate(par, "ANITGKL", [2, 3, 4], forbid_sequon=True) == ["N-X-S/T"]
    assert mc.check_candidate(par, "ANGSGKL", [2, 3, 4], forbid_sequon=True) == ["N-X-S/T"]
    assert mc.check_candidate(par, "ANKAGKL", [2, 3, 4], forbid_sequon=True) == []
    assert mc.check_candidate(par, "ANQTGKL", [2, 3, 4], forbid_sequon=True) == ["N-X-S/T"]
    assert mc.sequon_omit("TSSAE", [1, 2]) == {1: "N", 2: ""}
    assert mc.sequon_omit("NAEAE", [3]) == {3: "ST"}
    assert mc.sequon_omit("NPEAE", [3]) == {3: ""}


def test_stage_prep_variable_target_and_cli_paths(tmp_path, monkeypatch):
    aa1to3 = {"A": "ALA", "C": "CYS", "T": "THR", "N": "ASN", "G": "GLY", "E": "GLU"}
    monkeypatch.setattr(mc, "H", str(tmp_path))

    def write_complex(path, tgt_seq, bnd_seq):
        lines = [atom("A", i, "CA", 0.0, aa1to3[a]) for i, a in enumerate(tgt_seq, 1)]
        lines += [atom("B", i, "CA", 3.0 if i == 1 else 20.0, aa1to3[a]) for i, a in enumerate(bnd_seq, 1)]
        path.write_text("\n".join(lines) + "\nEND\n")

    picks_tsv = tmp_path / "picks.tsv"
    picks_tsv.write_text("name\tdesign_id\tsequence\nP63\td63\tAAEAA\nP86\td86\tAAEAA\nP215\td215\tAAEAA\n")
    rel_dir = tmp_path / "relaxed"
    rel_dir.mkdir()
    write_complex(rel_dir / "d63.pdb", "A" * 47 + "CTTNGT" + "A" * 10, "AAEAA")     # 63 aa
    write_complex(rel_dir / "d86.pdb", "A" * 56 + "CTTNGT" + "A" * 24, "AAEAA")     # 86 aa (arm1)
    write_complex(rel_dir / "d215.pdb", "A" * 185 + "CTTNGT" + "A" * 24, "AAEAA")   # 215 aa (arm2)

    run_dir = tmp_path / "run_ok"
    monkeypatch.setattr(sys, "argv", [
        "make_controls.py", "prep", "--run", str(run_dir),
        "--picks-tsv", str(picks_tsv),
        "--relaxed-template", str(rel_dir / "{design_id}.pdb"),
        "--forbid-sequon",
    ])
    mc.main()
    rows = mc.rd(str(run_dir / "prep" / "interface.tsv"))
    assert [r["name"] for r in rows] == ["P63", "P86", "P215"]

    # Target < 63 aa or missing CTTNGT sequon must fail
    for bad_name, tseq in [("short", "A" * 50 + "CTTNGT" + "A" * 6), ("noseq", "A" * 86)]:
        bad_picks = tmp_path / f"picks_{bad_name}.tsv"
        bad_picks.write_text(f"name\tdesign_id\tsequence\nBAD\t{bad_name}\tAAEAA\n")
        write_complex(rel_dir / f"{bad_name}.pdb", tseq, "AAEAA")
        monkeypatch.setattr(sys, "argv", [
            "make_controls.py", "prep", "--run", str(tmp_path / f"run_{bad_name}"),
            "--picks-tsv", str(bad_picks),
            "--relaxed-template", str(rel_dir / "{design_id}.pdb"),
        ])
        with pytest.raises(AssertionError):
            mc.main()
