"""Unit and integration tests for scripts/build_wetlab_testable_panel_2026_12_02.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_wetlab_testable_panel_2026_12_02 as mod  # noqa: E402


def _parse_fasta(path: Path) -> dict[str, tuple[str, str]]:
    records: dict[str, tuple[str, str]] = {}
    header = ""
    seq_parts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if header:
                rec_id = header[1:].split()[0]
                records[rec_id] = (header, "".join(seq_parts))
            header = line
            seq_parts = []
        elif line.strip():
            seq_parts.append(line.strip())
    if header:
        rec_id = header[1:].split()[0]
        records[rec_id] = (header, "".join(seq_parts))
    return records


def test_extract_chain_sequence_handles_string_and_list_ids(tmp_path: Path) -> None:
    p_str = tmp_path / "single.json"
    p_str.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": "MKLVA"}}]}),
        encoding="utf-8",
    )
    assert mod.extract_chain_sequence_from_af3_json(p_str, "A") == "MKLVA"

    p_list = tmp_path / "trimer.json"
    p_list.write_text(
        json.dumps(
            {
                "sequences": [
                    {"protein": {"id": "A", "sequence": "TARGET"}},
                    {"protein": {"id": ["B", "C", "D"], "sequence": "BINDER"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert mod.extract_chain_sequence_from_af3_json(p_list, "B") == "BINDER"
    with pytest.raises(KeyError):
        mod.extract_chain_sequence_from_af3_json(p_list, "Z")


def test_compute_denovo_proline_count_masks_wt_motif() -> None:
    wt = "PLIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
    clean_mini = "SEVEELAE" + wt[31:] + "ALKL"
    n_tot, n_denovo = mod.compute_denovo_proline_count(clean_mini, wt)
    assert n_tot == 1
    assert n_denovo == 0

    bad_mini = "SEVEPLAE" + wt[31:] + "ALKL"
    n_tot_bad, n_denovo_bad = mod.compute_denovo_proline_count(bad_mini, wt)
    assert n_tot_bad == 2
    assert n_denovo_bad == 1


def test_find_sequons_overlapping() -> None:
    assert mod.find_sequons("AAANGSAAANPSAAANAT") == ["NGS", "NAT"]
    assert mod.find_sequons("AAANPTAAA") == []


def test_build_panel_rejects_cys_denovo_pro_and_sequon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt_seq = "PLIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFNENNRRVIVSNTKLDNNWGREERQ"
    wt_json = tmp_path / "wt.json"
    wt_json.write_text(
        json.dumps({"sequences": [{"protein": {"id": "A", "sequence": wt_seq}}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(mod, "WT_GAL3C_REF_JSON_REL", "wt.json")

    def run_with_seq(bad_seq: str) -> None:
        bad_json = tmp_path / "bad.json"
        bad_json.write_text(
            json.dumps({"sequences": [{"protein": {"id": "A", "sequence": bad_seq}}]}),
            encoding="utf-8",
        )
        spec = mod.ConstructSpec(
            order_index=1,
            construct_id="bad_construct",
            arm="Arm 3",
            arm_label="Test",
            priority="Test",
            source_cand_id="bad",
            source_json_rel="bad.json",
            chain_id="A",
            expected_len=len(bad_seq),
            free_terminus="C-term",
            tag_scheme="C-term GSHHHHHH",
        )
        monkeypatch.setattr(mod, "CONSTRUCT_SPECS", (spec,))
        mod.build_panel(tmp_path, tmp_path / "out")

    with pytest.raises(ValueError, match="n_cys"):
        run_with_seq("AC" + wt_seq[31:])
    with pytest.raises(ValueError, match="n_denovo_pro"):
        run_with_seq("AP" + wt_seq[31:])
    with pytest.raises(ValueError, match="n_sequons"):
        run_with_seq("NGT" + wt_seq[31:])


def test_build_panel_real_repo_outputs_and_consistency(tmp_path: Path) -> None:
    out_dir = tmp_path / "wetlab_panel"
    res = mod.build_panel(REPO_ROOT, out_dir)
    assert res["n_constructs"] == 16

    tsv_path = Path(res["tsv_path"])
    fasta_path = Path(res["fasta_path"])
    md_path = Path(res["md_path"])
    assert tsv_path.is_file()
    assert fasta_path.is_file()
    assert md_path.is_file()

    with tsv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 16

    fasta_recs = _parse_fasta(fasta_path)
    # 16 bare records + 16 His-tagged records (15 C-term _His6 + 1 Arm 2 N-term _N_His6)
    assert len(fasta_recs) == 32

    by_id = {r["construct_id"]: r for r in rows}
    for row in rows:
        cid = row["construct_id"]
        bare_seq = row["sequence_bare"]
        assert int(row["seq_len_aa"]) == len(bare_seq)
        assert int(row["n_cys"]) == 0
        assert int(row["n_denovo_pro"]) == 0
        assert int(row["n_sequons_bare"]) == 0
        assert bare_seq.count("C") == 0
        assert mod.find_sequons(bare_seq) == []

        assert cid in fasta_recs
        _, fasta_bare = fasta_recs[cid]
        assert fasta_bare == bare_seq

        if row["free_terminus"] == "C-term":
            his_id = row["his6_construct_id"]
            his_seq = row["sequence_his6"]
            assert his_id == f"{cid}_His6"
            assert his_seq == bare_seq + mod.HIS6_CTERM_TAG
            assert int(row["ordered_len_aa"]) == len(his_seq)
            assert his_id in fasta_recs
            assert fasta_recs[his_id][1] == his_seq
        else:
            assert cid == "arm2_wt_gal3c_s1_rib_bb07_sol02"
            his_id = row["his6_construct_id"]
            his_seq = row["sequence_his6"]
            assert his_id == f"{cid}_N_His6"
            assert his_seq == mod.HIS6_NTERM_TAG + bare_seq
            assert his_seq.startswith("MHHHHHHGSGEIAAIK")
            assert len(his_seq) == len(bare_seq) + 9 == 224
            assert int(row["ordered_len_aa"]) == 224
            assert his_seq.count("C") == 0
            assert mod.find_sequons(his_seq) == []
            assert row["his6_junction_sequons"] == "0"
            assert his_id in fasta_recs
            assert fasta_recs[his_id][1] == his_seq
            assert "N-term MHHHHHHGS" in fasta_recs[cid][0]
            assert "N-term_MHHHHHHGS" in fasta_recs[his_id][0]

        for folder in row["pse_folders"].split("; "):
            assert Path(folder).is_dir(), f"Missing .pse folder: {folder}"

    # Verify exact monomer-vs-trimer matching across all 6 pairs
    pairs = [
        ("arm1_wt_gal3c_monomer", "arm2_wt_gal3c_s1_rib_bb07_sol02", "suffix"),
        ("arm3_single_104_m01", "arm4_trimer_104_m01_h7_cctri", "prefix"),
        ("arm3_single_s1_bb08_sol01", "arm4_trimer_s1_bb08_sol01_cctri7h", "prefix"),
        ("arm3_single_s1_bb06_sol02", "arm4_trimer_s1_bb06_sol02_mcmc6h", "prefix"),
        ("arm3_single_s2_cp_bb02_sol02", "arm4_trimer_s2_cp_bb02_sol02_hbnet5h", "prefix"),
        ("arm3_single_s2_cp_bb11_sol02", "arm4_trimer_s2_cp_bb11_sol02_cctri4h", "prefix"),
    ]
    for mono_id, tri_id, pos in pairs:
        m_seq = by_id[mono_id]["sequence_bare"]
        t_seq = by_id[tri_id]["sequence_bare"]
        if pos == "prefix":
            assert t_seq.startswith(m_seq)
        else:
            assert t_seq.endswith(m_seq)

    md_text = md_path.read_text(encoding="utf-8")
    for row in rows:
        assert row["construct_id"] in md_text
    assert "file://<HOME>/protein-design/factorC-binder/" in md_text
    assert "md_completed_2026-12-02" in md_text
    assert "MHHHHHHGS" in md_text
    assert "arm2_wt_gal3c_s1_rib_bb07_sol02_N_His6" in md_text
    assert "BL21(DE3) at 18 °C" in md_text
    assert "EDTA-free protease inhibitor cocktail + 1 mM PMSF" in md_text
    assert "N-term His-SUMO" not in md_text
    assert "N-SUMO vector" not in md_text

    r12 = by_id["arm4_trimer_104_m01_h7_cctri"]
    assert "50 ns final 10.96 A" in r12["md_status"]
    assert "0-50 ns mean 11.40 A" in r12["md_status"]
    assert "50 ns final 1.15 A" in r12["md_status"]
    assert "0-50 ns mean 1.26 A" in r12["md_status"]

    r13 = by_id["arm4_trimer_s1_bb08_sol01_cctri7h"]
    for tok in (
        "751 frames",
        "99.60%",
        "98.27%",
        "100.0%",
        "11.22 A",
        "11.36 A",
        "1.08 A",
        "early_stop_was_false_positive_full_chain=true",
    ):
        assert tok in r13["md_status"]
        assert tok in md_text
    assert "md_completed_2026-12-02" in r13["pse_folders"]
