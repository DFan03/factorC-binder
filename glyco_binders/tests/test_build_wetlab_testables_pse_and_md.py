from __future__ import annotations

import gzip
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from glyco_binders.scripts import build_wetlab_testables_pse_and_md as mod


def test_build_construct_specs_matches_panel_tsv() -> None:
    tsv_path = Path("<HOME>/protein-design/factorC-binder/results/wetlab_testable_panel_2026-12-02/wetlab_testable_panel_2026-12-02.tsv")
    specs = mod.build_construct_specs(tsv_path, Path("<HOME>/protein-design/factorC-binder"))
    assert len(specs) == 16

    # Arm 1 monomer
    assert specs[0]["pse_filename"] == "01_arm1_wt_gal3c_monomer_His6.pse"
    assert specs[0]["binder_chains"] == ["B"]
    assert specs[0]["tag_mode"] == "cterm"
    assert specs[0]["expected_seq"].endswith("GSHHHHHH")

    # Arm 2 N-term trimer
    assert specs[1]["pse_filename"] == "02_arm2_wt_gal3c_s1_rib_bb07_sol02_His6.pse"
    assert specs[1]["binder_chains"] == ["B", "C", "D"]
    assert specs[1]["tag_mode"] == "nterm"
    assert specs[1]["tag_seq"] == "HHHHHHGS"
    assert specs[1]["expected_seq"].startswith("HHHHHHGS")
    assert len(specs[1]["expected_seq"]) == 223

    # Arm 3 monomers (03..11)
    for sp in specs[2:11]:
        assert sp["binder_chains"] == ["B"]
        assert sp["tag_mode"] == "cterm"
        assert sp["expected_seq"].endswith("GSHHHHHH")

    # Arm 4 trimers (12..16)
    for sp in specs[11:16]:
        assert sp["binder_chains"] == ["B", "C", "D"]
        assert sp["tag_mode"] == "cterm"
        assert sp["expected_seq"].endswith("GSHHHHHH")
    assert specs[15]["pse_filename"] == "16_arm4_trimer_s2_cp_bb11_sol02_cctri4h_His6.pse"


def test_render_his6_pse_mocked_cterm_and_nterm(tmp_path: Path) -> None:
    cif_path = tmp_path / "model.cif"
    cif_path.write_text("data_mock\n", encoding="utf-8")

    class FakeCmd:
        def __init__(self, expected_seq: str, chains: list[str]) -> None:
            self.expected_seq = expected_seq
            self.chains = chains
            self.calls: list[str] = []
            self.util = MagicMock()

        def __getattr__(self, name: str):
            def _fn(*args, **kwargs):
                self.calls.append(name)
                return None
            return _fn

        def get_coords(self, sel: str, state: int = 1):
            if "not (" in sel:
                return np.array([[10.0, 0.0, 0.0]])
            return np.array([[0.0, 0.0, 0.0]])

        def count_atoms(self, sel: str) -> int:
            if sel == "his6_tag":
                return 70 * len(self.chains)
            return 10

        def get_fastastr(self, sel: str) -> str:
            return f">complex_ch\n{self.expected_seq}\n"

        def save(self, path: str) -> None:
            Path(path).write_bytes(b"PSE_MOCK")

    editor_mock = MagicMock()
    spec_cterm = {
        "order_index": 3,
        "construct_id": "arm3_single_104_m01",
        "bare_len": 80,
        "expected_seq": "A" * 80 + "GSHHHHHH",
        "tag_mode": "cterm",
        "tag_seq": "GSHHHHHH",
        "is_trimer": False,
        "binder_chains": ["B"],
        "cif_path": str(cif_path),
        "pse_filename": "03_arm3_single_104_m01_His6.pse",
    }
    out1 = tmp_path / spec_cterm["pse_filename"]
    res1 = mod.render_his6_pse_for_construct(spec_cterm, out1, cmd_mod=FakeCmd(spec_cterm["expected_seq"], ["B"]), editor_mod=editor_mock)
    assert res1["his6_tag_atoms"] == 70
    assert editor_mock.attach_amino_acid.call_count == 8

    editor_mock.reset_mock()
    spec_nterm = {
        "order_index": 2,
        "construct_id": "arm2_wt_gal3c_s1_rib_bb07_sol02",
        "bare_len": 215,
        "expected_seq": "HHHHHHGS" + "G" * 215,
        "tag_mode": "nterm",
        "tag_seq": "HHHHHHGS",
        "is_trimer": True,
        "binder_chains": ["B", "C", "D"],
        "cif_path": str(cif_path),
        "pse_filename": "02_arm2_wt_gal3c_s1_rib_bb07_sol02_His6.pse",
    }
    out2 = tmp_path / spec_nterm["pse_filename"]
    res2 = mod.render_his6_pse_for_construct(spec_nterm, out2, cmd_mod=FakeCmd(spec_nterm["expected_seq"], ["B", "C", "D"]), editor_mod=editor_mock)
    assert res2["his6_tag_atoms"] == 210
    assert editor_mock.attach_amino_acid.call_count == 24


def test_build_stride_aligned_traj_pdb_and_gzip(tmp_path: Path) -> None:
    traj = tmp_path / "traj.pdb"
    lines: list[str] = []
    # Build 21 frames with Sushi 4 CA atoms (resi 1..15) + glycan E..P + solvent HOH
    base_coords = [(float(i), 0.5 * (i % 3), 0.2 * (i % 5)) for i in range(15)]
    for f in range(21):
        lines.append(f"MODEL     {f + 1:4d}\n")
        lines.append("CRYST1  100.000  100.000  100.000  90.00  90.00  90.00 P 1           1\n")
        serial = 1
        shift = float(f) * 2.0
        for r_i, (x, y, z) in enumerate(base_coords, start=1):
            lines.append(f"ATOM  {serial:5d}  CA  ALA A{r_i:4d}    {x+shift:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
            serial += 1
        for ch_idx, ch in enumerate("EFGHIJKLMNOP", start=1):
            lines.append(f"HETATM{serial:5d}  C1  GAL {ch}{ch_idx:4d}    {20.0+ch_idx+shift:8.3f}{1.0:8.3f}{1.0:8.3f}  1.00  0.00           C\n")
            serial += 1
        lines.append(f"HETATM{serial:5d}  O   HOH W   1    {50.0:8.3f}{50.0:8.3f}{50.0:8.3f}  1.00  0.00           O\n")
        lines.append("ENDMDL\n")
    traj.write_text("".join(lines), encoding="utf-8")

    aligned = tmp_path / "aligned.pdb"
    info = mod.build_stride_aligned_traj_pdb(traj, aligned, stride=10)
    assert info["n_total_frames"] == 21
    assert info["n_selected_frames"] == 3  # frames 0, 10, 20
    txt = aligned.read_text(encoding="utf-8")
    assert "HOH" not in txt
    assert txt.count("MODEL ") == 3

    gz_path = tmp_path / "traj.pdb.gz"
    mod.gzip_file_preserve_source(traj, gz_path)
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        assert fh.read() == traj.read_text(encoding="utf-8")
