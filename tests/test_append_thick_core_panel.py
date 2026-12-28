"""100%-mocked unit & temp-dir integration tests for append_thick_core_panel.py."""
from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "glyco_binders" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import append_thick_core_panel as mod  # noqa: E402


def test_extract_and_verify_constructs_real_tsvs() -> None:
    recs = mod.extract_and_verify_constructs(REPO_ROOT)
    assert len(recs) == 6
    by_idx = {r["order_index"]: r for r in recs}

    assert by_idx[17]["external_name"] == "MG3Db_S1a_SMP2_CHis_Mo"
    assert by_idx[18]["external_name"] == "MG3Db_S1a_SMP2_MCMC6h_CHis_Tri"
    assert by_idx[19]["external_name"] == "MG3H3c_S1b_SMP2_CHis_Mo"
    assert by_idx[20]["external_name"] == "MG3H3c_S1b_SMP2_HBNet5h_CHis_Tri"
    assert by_idx[21]["external_name"] == "MG3H3c_S1c_SMP1_CHis_Mo"
    assert by_idx[22]["external_name"] == "MG3H3c_S1c_SMP1_MCMC6h_CHis_Tri"

    assert (by_idx[17]["seq_len_aa"], by_idx[17]["ordered_len_aa"]) == (120, 128)
    assert (by_idx[18]["seq_len_aa"], by_idx[18]["ordered_len_aa"]) == (167, 175)
    assert (by_idx[19]["seq_len_aa"], by_idx[19]["ordered_len_aa"]) == (139, 147)
    assert (by_idx[20]["seq_len_aa"], by_idx[20]["ordered_len_aa"]) == (179, 187)
    assert (by_idx[21]["seq_len_aa"], by_idx[21]["ordered_len_aa"]) == (144, 152)
    assert (by_idx[22]["seq_len_aa"], by_idx[22]["ordered_len_aa"]) == (191, 199)

    for mo_idx, tri_idx in [(17, 18), (19, 20), (21, 22)]:
        mo = by_idx[mo_idx]
        tri = by_idx[tri_idx]
        assert tri["sequence_bare"].startswith(mo["sequence_bare"])
        assert tri["sequence_bare"][mo["seq_len_aa"] :].startswith("GEIAAIK")
        for r in (mo, tri):
            assert r["n_cys"] == 0
            assert r["n_pro_native_gal3c"] == 1
            assert r["n_denovo_pro"] == 0
            assert r["n_sequons_bare"] == 0
            assert r["his6_junction_sequons"] == 0
            assert r["sequence_his6"] == r["sequence_bare"] + "GSHHHHHH"


def test_check_hygiene_rejects_violations() -> None:
    good = "SEVAERVRAFHFNPRFNENNRRVIVS"
    mod.check_hygiene(good, good + "GSHHHHHH", "good")

    with pytest.raises(ValueError, match="Cys"):
        mod.check_hygiene("C" + good, "C" + good + "GSHHHHHH", "cys")
    with pytest.raises(ValueError, match="native Gal-3C Pro"):
        mod.check_hygiene("P" + good, "P" + good + "GSHHHHHH", "pro")
    with pytest.raises(ValueError, match="sequons"):
        mod.check_hygiene("NGT" + good, "NGT" + good + "GSHHHHHH", "seq")
    with pytest.raises(ValueError, match="sequons"):
        mod.check_hygiene(good + "N", good + "NGSHHHHHH", "jxn_seq")


def test_render_apo_monomer_his6_pse_mocked(tmp_path: Path) -> None:
    cif = tmp_path / "apo.cif"
    cif.write_text("data_mock\n", encoding="utf-8")

    class FakeCmd:
        def __init__(self, expected_seq: str) -> None:
            self.expected_seq = expected_seq
            self.util = MagicMock()

        def __getattr__(self, name: str):
            return lambda *a, **kw: None

        def get_coords(self, sel: str, state: int = 1):
            if "not (" in sel:
                return np.array([[10.0, 0.0, 0.0]])
            return np.array([[0.0, 0.0, 0.0]])

        def count_atoms(self, sel: str) -> int:
            return 70 if sel == "his6_tag" else 10

        def get_fastastr(self, sel: str) -> str:
            return f">complex_A\n{self.expected_seq}\n"

        def save(self, path: str) -> None:
            Path(path).write_bytes(b"PSE_APO_MOCK")

    editor = MagicMock()
    bare = "A" * 120
    exp_seq = bare + "GSHHHHHH"
    spec = {
        "order_index": 17,
        "external_name": "MG3Db_S1a_SMP2_CHis_Mo",
        "seq_len_aa": 120,
        "sequence_his6": exp_seq,
        "pocket_trp_resi": 63,
        "cif_path": str(cif),
    }
    out_pse = tmp_path / "17_MG3Db_S1a_SMP2_CHis_Mo.pse"
    res = mod.render_apo_monomer_his6_pse(spec, out_pse, cmd_mod=FakeCmd(exp_seq), editor_mod=editor)
    assert res["his6_tag_atoms"] == 70
    assert res["seq_len"] == 128
    assert res["size_bytes"] > 0
    assert editor.attach_amino_acid.call_count == 8


def test_append_to_panel_files_idempotent_in_tmp(tmp_path: Path) -> None:
    src_panel = REPO_ROOT / "results" / "wetlab_testable_panel_2026-12-02"
    tmp_panel = tmp_path / "panel"
    tmp_panel.mkdir()
    for fname in (
        "NAMING_MAP.tsv",
        "wetlab_testable_panel_2026-12-02.tsv",
        "wetlab_testable_panel_EXTERNAL_NAMES_2026-12-02.fasta",
        "wetlab_testable_panel_2026-12-02.fasta",
        "WETLAB_ORDERING_SUMMARY_2026-12-02.md",
    ):
        shutil.copy2(src_panel / fname, tmp_panel / fname)

    tmp_pse_dir = tmp_panel / "testables_pse_and_md"
    tmp_pse_dir.mkdir()
    shutil.copy2(src_panel / "testables_pse_and_md" / "README.md", tmp_pse_dir / "README.md")
    for p in (src_panel / "testables_pse_and_md").glob("*.pse"):
        shutil.copy2(p, tmp_pse_dir / p.name)
    for mo_pse in (
        "17_MG3Db_S1a_SMP2_CHis_Mo.pse",
        "19_MG3H3c_S1b_SMP2_CHis_Mo.pse",
        "21_MG3H3c_S1c_SMP1_CHis_Mo.pse",
    ):
        (tmp_pse_dir / mo_pse).write_bytes(b"MOCK_MO_PSE")

    recs = mod.extract_and_verify_constructs(REPO_ROOT)
    # Run twice to verify idempotency
    mod.append_to_panel_files(recs, panel_dir=tmp_panel, copy_trimer_pses=True)
    res = mod.append_to_panel_files(recs, panel_dir=tmp_panel, copy_trimer_pses=True)
    assert res == {
        "n_rows_naming_map": 22,
        "n_rows_tsv": 22,
        "n_ext_fasta": 22,
        "n_int_fasta": 44,
    }
    ver = mod.verify_panel_outputs(tmp_panel, expected_count=22)
    assert ver["n_constructs"] == 22
    assert ver["fasta_tsv_exact_matches"] == 22
    assert ver["nonempty_pse_count"] == 22

    # Check row #15 MD update
    with (tmp_panel / "wetlab_testable_panel_2026-12-02.tsv").open("r", encoding="utf-8") as fh:
        rows = {int(r["order_index"]): r for r in csv.DictReader(fh, delimiter="\t")}
    assert rows[15]["md_status"] == mod.ROW15_MD_STATUS
