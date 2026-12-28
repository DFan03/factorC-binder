#!/usr/bin/env python3
"""100%-mocked unit tests for pre-scoring relaxation (`relax_before_score.py`) and pipeline wiring."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import run_wave16b_wt_n174_homotrimer as wt174  # noqa: E402
import score_mini_gal3_v2_stage2 as s2_scorer  # noqa: E402
import score_optA_holo_a3g3f as opta_scorer  # noqa: E402


def _write_minimal_protein_cif(path: Path) -> None:
    lines = [
        "data_test",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
    ]
    serial = 1
    for cid, x_off in (("A", 0.0), ("B", 20.0)):
        for rid in (1, 2, 3):
            for an, el, dx in (("N", "N", 0.0), ("CA", "C", 1.45), ("C", "C", 2.9), ("O", "O", 3.5)):
                lines.append(
                    f"ATOM {serial} {el} {an} ALA {cid} {rid} {x_off + dx:.3f} {rid * 3.8:.3f} 0.000 {rid} {cid}"
                )
                serial += 1
    lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_minimal_glyco_cif(path: Path, *, bond_dist_A: float = 1.43) -> Path:
    """Write a minimal target (A: ASN+CYS-CYS) + binder (B) + 2-sugar (C=NAG, D=GAL) CIF + AF3 JSON."""
    lines = [
        "data_glyco_test",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "ATOM 1 N N CYS A 1 0.000 0.000 0.000 1 A",
        "ATOM 2 C CA CYS A 1 1.450 0.000 0.000 1 A",
        "ATOM 3 C C CYS A 1 2.000 1.400 0.000 1 A",
        "ATOM 4 O O CYS A 1 1.300 2.400 0.000 1 A",
        "ATOM 5 C CB CYS A 1 2.000 -0.800 1.200 1 A",
        "ATOM 6 S SG CYS A 1 1.500 -2.500 1.200 1 A",
        "ATOM 7 N N ASN A 2 3.300 1.500 0.000 2 A",
        "ATOM 8 C CA ASN A 2 4.000 2.800 0.000 2 A",
        "ATOM 9 C C ASN A 2 5.500 2.600 0.000 2 A",
        "ATOM 10 O O ASN A 2 6.000 1.500 0.000 2 A",
        "ATOM 11 C CB ASN A 2 3.500 3.700 1.200 2 A",
        "ATOM 12 C CG ASN A 2 4.200 5.000 1.200 2 A",
        "ATOM 13 O OD1 ASN A 2 5.400 5.100 1.200 2 A",
        "ATOM 14 N ND2 ASN A 2 3.400 6.000 1.200 2 A",
        "ATOM 15 N N CYS A 3 6.200 3.700 0.000 3 A",
        "ATOM 16 C CA CYS A 3 7.600 3.700 0.000 3 A",
        "ATOM 17 C C CYS A 3 8.200 5.100 0.000 3 A",
        "ATOM 18 O O CYS A 3 7.500 6.100 0.000 3 A",
        "ATOM 19 C CB CYS A 3 8.200 2.800 1.100 3 A",
        "ATOM 20 S SG CYS A 3 1.500 -2.500 3.220 3 A",
        "ATOM 21 N N ALA B 1 15.000 0.000 0.000 1 B",
        "ATOM 22 C CA ALA B 1 16.450 0.000 0.000 1 B",
        "ATOM 23 C C ALA B 1 17.000 1.400 0.000 1 B",
        "ATOM 24 O O ALA B 1 16.300 2.400 0.000 1 B",
        "ATOM 25 C CB ALA B 1 17.000 -0.800 1.200 1 B",
        f"HETATM 26 C C1 NAG C 1 3.400 {6.0 + bond_dist_A:.3f} 1.200 1 C",
        "HETATM 27 C C2 NAG C 1 4.600 8.200 1.200 1 C",
        "HETATM 28 N N2 NAG C 1 5.800 7.400 1.200 1 C",
        "HETATM 29 C C7 NAG C 1 6.900 8.100 1.200 1 C",
        "HETATM 30 O O7 NAG C 1 6.900 9.300 1.200 1 C",
        "HETATM 31 C C8 NAG C 1 8.200 7.400 1.200 1 C",
        "HETATM 32 O O4 NAG C 1 3.400 10.500 1.200 1 C",
        f"HETATM 33 C C1 GAL D 1 3.400 {10.5 + bond_dist_A:.3f} 1.200 1 D",
        "HETATM 34 O O4 GAL D 1 3.400 14.500 1.200 1 D",
        "#",
        "loop_",
        "_struct_conn.id",
        "_struct_conn.conn_type_id",
        "_struct_conn.ptnr1_label_asym_id",
        "_struct_conn.ptnr1_label_seq_id",
        "_struct_conn.ptnr1_label_atom_id",
        "_struct_conn.ptnr2_label_asym_id",
        "_struct_conn.ptnr2_label_seq_id",
        "_struct_conn.ptnr2_label_atom_id",
        "1 covale A 2 ND2 C 1 C1",
        "2 covale C 1 O4 D 1 C1",
        "#",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    af3_json = path.with_suffix(".json")
    af3_json.write_text(
        json.dumps(
            {
                "bondedAtomPairs": [
                    [["A", 2, "ND2"], ["C", 1, "C1"]],
                    [["C", 1, "O4"], ["D", 1, "C1"]],
                ]
            }
        ),
        encoding="utf-8",
    )
    return af3_json


class _FakeTmolWorker:
    def __init__(self, *, mode: str = "ok") -> None:
        self.mode = mode
        self.on_fail = "raise"
        self.calls: list[tuple[Path, Path]] = []

    def relax(self, in_cif: str | Path, out_cif: str | Path, *, focus_chains: Sequence[str] = ()) -> dict[str, Any]:
        del focus_chains
        src, dst = Path(in_cif), Path(out_cif)
        self.calls.append((src, dst))
        if self.mode == "reject_glycan":
            return {"ok": False, "error": "ValueError: incompatible sugar CCD", "skipped": True}
        if self.mode == "break_bond":
            # Write a CIF where C:1:C1 was displaced by +5 A (broken bond!)
            txt = src.read_text(encoding="utf-8").replace("7.430", "12.430")
            dst.write_text(txt, encoding="utf-8")
            return {"ok": True, "E_before": 10.0, "E_after": -50.0, "ca_rmsd": 0.4, "relax_sec": 0.2}
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        return {"ok": True, "E_before": 10.0, "E_after": -50.0, "ca_rmsd": 0.4, "relax_sec": 0.2}

    def close(self) -> None:
        return None


class _FakeOpenMMWorker:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, Path, Path | None]] = []

    def relax(self, in_cif: Path, out_cif: Path, *, af3_json: Path | None = None) -> dict[str, Any]:
        self.calls.append((Path(in_cif), Path(out_cif), af3_json))
        Path(out_cif).write_text(Path(in_cif).read_text(encoding="utf-8"), encoding="utf-8")
        return {
            "ok": True,
            "backend": "openmm_glycam",
            "platform": "OpenCL",
            "E_before": -100.0,
            "E_after": -250.0,
            "ca_rmsd": 0.25,
            "relax_sec": 1.1,
        }

    def close(self) -> None:
        return None


def test_relaxed_cif_path_and_cif_has_glycans(tmp_path: Path) -> None:
    p_cif = tmp_path / "cand_model.cif"
    g_cif = tmp_path / "glyco_model.cif"
    _write_minimal_protein_cif(p_cif)
    _write_minimal_glyco_cif(g_cif)

    assert rbs.relaxed_cif_path(p_cif) == tmp_path / "cand_model_relaxed.cif"
    assert rbs.relaxed_cif_path(tmp_path / "cand_model_relaxed.cif") == tmp_path / "cand_model_relaxed.cif"
    assert rbs.cif_has_glycans(p_cif) is False
    assert rbs.cif_has_glycans(g_cif) is True

    pairs = rbs.extract_covale_pairs_from_cif(g_cif)
    assert pairs == [(("A", 2, "ND2"), ("C", 1, "C1")), (("C", 1, "O4"), ("D", 1, "C1"))]


def test_patch_cif_coords_preserves_struct_conn_and_patches_xyz(tmp_path: Path) -> None:
    g_cif = tmp_path / "glyco_model.cif"
    out_cif = tmp_path / "glyco_model_relaxed.cif"
    _write_minimal_glyco_cif(g_cif)

    cx = structure.load_structure(g_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    cmap: dict[tuple[str, int, str], tuple[float, float, float]] = {}
    for cid, ch in cx.all_chains.items():
        for ai in range(len(ch.xyz)):
            ri = int(ch.atom_res[ai])
            x, y, z = ch.xyz[ai] + np.array([1.0, 0.0, 0.0])
            cmap[(cid, int(ch.resids[ri]), str(ch.atom_names[ai]).strip().upper())] = (float(x), float(y), float(z))

    n_mapped, n_heavy = rbs.patch_cif_coords(g_cif, out_cif, cmap)
    assert n_mapped == n_heavy == 34
    assert "_struct_conn.conn_type_id" in out_cif.read_text(encoding="utf-8")
    cx_out = structure.load_structure(out_cif, target_chain="A", binder_chain="B", glycan_chain_ids=None)
    assert np.allclose(cx_out.all_chains["D"].xyz[0], cx.all_chains["D"].xyz[0] + np.array([1.0, 0.0, 0.0]), atol=1e-3)


def test_build_glycam_pdb_from_cif_uses_struct_conn_when_no_json(tmp_path: Path) -> None:
    g_cif = tmp_path / "glyco_model.cif"
    _write_minimal_glyco_cif(g_cif)
    out_pdb = tmp_path / "out_glycam.pdb"

    meta = rbs._build_glycam_pdb_from_cif(g_cif, out_pdb, af3_json=None)
    txt = out_pdb.read_text(encoding="utf-8")
    assert "NLN A   2" in txt
    assert "4YB C   1" in txt
    assert "0LB D   1" in txt
    assert "C2N" in txt and "O2N" in txt and "CME" in txt
    assert "SSBOND" in txt
    assert len(meta["glycosidic_bonds"]) == 2
    assert len(meta["disulfide_bonds"]) == 1


def test_prescore_relaxer_routing_and_openmm_fallback(tmp_path: Path) -> None:
    p_cif = tmp_path / "prot_model.cif"
    g_cif = tmp_path / "glyco_model.cif"
    _write_minimal_protein_cif(p_cif)
    g_json = _write_minimal_glyco_cif(g_cif)

    # 1. Protein-only routes strictly to tmol
    tm_ok = _FakeTmolWorker(mode="ok")
    om_1 = _FakeOpenMMWorker()
    with rbs.PreScoreRelaxer(
        tmol_relaxer_factory=lambda: tm_ok,
        openmm_relaxer_factory=lambda: om_1,
    ) as rx:
        res_p = rx.relax(p_cif)
        assert res_p["ok"] is True
        assert res_p["backend"] == "tmol"
        assert Path(res_p["relaxed_cif"]).exists()
        assert len(tm_ok.calls) == 1
        assert len(om_1.calls) == 0

        # Second call hits cache without recomputing
        res_p2 = rx.relax(p_cif)
        assert res_p2["backend"] == "cached"
        assert len(tm_ok.calls) == 1

    # 2. Glycoprotein where tmol rejects sugar CCD -> auto-fallback to OpenMM GLYCAM06j
    tm_rej = _FakeTmolWorker(mode="reject_glycan")
    om_2 = _FakeOpenMMWorker()
    with rbs.PreScoreRelaxer(
        tmol_relaxer_factory=lambda: tm_rej,
        openmm_relaxer_factory=lambda: om_2,
        cache=False,
    ) as rx:
        res_g = rx.relax(g_cif, af3_json=g_json)
        assert res_g["ok"] is True
        assert res_g["backend"] == "openmm_glycam"
        assert "tmol_rejected" in res_g["tmol_fallback_reason"]
        assert len(tm_rej.calls) == 1
        assert len(om_2.calls) == 1

    # 3. Glycoprotein where tmol breaks covalent bond -> rejected by verifier -> fallback to OpenMM
    tm_brk = _FakeTmolWorker(mode="break_bond")
    om_3 = _FakeOpenMMWorker()
    with rbs.PreScoreRelaxer(
        tmol_relaxer_factory=lambda: tm_brk,
        openmm_relaxer_factory=lambda: om_3,
        cache=False,
    ) as rx:
        res_b = rx.relax(g_cif, af3_json=g_json)
        assert res_b["ok"] is True
        assert res_b["backend"] == "openmm_glycam"
        assert res_b["tmol_fallback_reason"] == "tmol_postcheck_failed:broken_glycan_bonds"
        assert len(om_3.calls) == 1


def test_stage2_and_wt_n174_and_opta_relax_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A. Stage 2 scorer invokes relaxer when relax=True
    from test_score_mini_gal3_v2_stage2 import _write_hd2x_fixture

    monomer_seq = mg3v2.GAL3_V2_WT_C173S_SEQ + ("KIAELIKKLAEILKKAIELLKK" * 3)
    cc_seq, _phase, _ = mg3v2.extend_coiled_coil_heptads("CC-Tri-32", target_heptads=5)
    sub_seq = monomer_seq + "AEAAK" + cc_seq
    cc_start = len(monomer_seq) + 5
    cand_id = "test_mon01_aeaak_cc_tri_32"

    stage2_dir = tmp_path / "stage2"
    stage2_dir.mkdir()
    (stage2_dir / "stage2_colab_shards_manifest.json").write_text(
        json.dumps(
            {
                "constructs": [
                    {
                        "cand_id": cand_id,
                        "monomer_id": "test_mon01",
                        "bb_id": "bb01",
                        "stalk_id": "CC-Tri-32",
                        "stalk_orientation": "PARALLEL_C3",
                        "cc_start_idx0": cc_start,
                        "cc_len": len(cc_seq),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    p3x = stage2_dir / "af3_out_colab" / "shard_3x" / "val_af3" / f"{cand_id}_apo3x_s101"
    p3x.mkdir(parents=True)
    cif3 = mg3v2._build_smoke_homotrimer_cif(
        p3x / f"{p3x.name}_model.cif", subunit_seq=sub_seq, cc_start_idx0=cc_start, cc_len=len(cc_seq)
    )
    conf3 = mg3v2._build_smoke_homotrimer_confidences(
        cif3, cc_start_idx0=cc_start, cc_len=len(cc_seq), cc_inter_pae=1.15, cc_plddt=91.0
    )
    (p3x / f"{p3x.name}_confidences.json").write_text(json.dumps(conf3), encoding="utf-8")
    (p3x / f"{p3x.name}_summary_confidences.json").write_text(
        json.dumps({"iptm": 0.45, "ptm": 0.78, "ranking_score": 0.61, "chain_pair_iptm": [[0.9, 0.44, 0.45], [0.44, 0.9, 0.43], [0.45, 0.43, 0.9]]}),
        encoding="utf-8",
    )
    phd = stage2_dir / "af3_out_colab" / "shard_hd" / "val_af3" / "test_mon01_hd2x_s101"
    _write_hd2x_fixture(phd, monomer_seq=monomer_seq, inter_pae=24.0, iptm=0.14)

    tm_s2 = _FakeTmolWorker(mode="ok")
    rx_s2 = rbs.PreScoreRelaxer(tmol_relaxer_factory=lambda: tm_s2)
    rep_s2 = s2_scorer.score_stage2_directory(stage2_dir=stage2_dir, relax=True, relaxer=rx_s2)
    assert rep_s2["relax"] is True
    assert len(tm_s2.calls) == 2  # 1x 3x trimer + 1x 2x hd2x
    assert (p3x / f"{p3x.name}_model_relaxed.cif").exists()

    # B. w16b._score_pooled_state + wt174.score_wt_n174_outputs relax before scoring
    pred_dir = tmp_path / "wt_pred"
    sdir = pred_dir / "seed-101_sample-0"
    sdir.mkdir(parents=True)
    g_cif = sdir / "model.cif"
    g_json = _write_minimal_glyco_cif(g_cif)
    (sdir / "summary_confidences.json").write_text(json.dumps({"ranking_score": 0.8}), encoding="utf-8")
    (sdir / "confidences.json").write_text(json.dumps({"pae": [[1.0]], "atom_plddts": [90.0]}), encoding="utf-8")

    seen_struct_paths: list[Path] = []

    def _fake_score_wave16_complex_state(
        *,
        state_name: str,
        struct_path: Path | None = None,
        summary_json: Any = None,
        confidences_json: Any = None,
        af3_json: Any = None,
        binder_chains: Sequence[str] = ("B", "C", "D"),
        requires_sushi4_lock: bool = False,
        full_bare_map: Any = None,
        max_bond_len_A: float = 2.2,
    ) -> dict[str, Any]:
        del summary_json, confidences_json, af3_json, binder_chains, requires_sushi4_lock, full_bare_map, max_bond_len_A
        assert struct_path is not None
        seen_struct_paths.append(Path(struct_path))
        return {"state_name": state_name, "state_pass": True, "intact": True, "n_broken_glycan_bonds": 0}

    monkeypatch.setattr(w16, "score_wave16_complex_state", _fake_score_wave16_complex_state)

    om_wt = _FakeOpenMMWorker()
    rx_wt = rbs.PreScoreRelaxer(
        tmol_relaxer_factory=lambda: _FakeTmolWorker(mode="reject_glycan"),
        openmm_relaxer_factory=lambda: om_wt,
    )
    cand = {"cand_id": "c1", "binder_chains": [{"chain_id": "B"}]}
    sc = w16b._score_pooled_state(
        cand=cand,
        state_name="pos_n624_a3g3f",
        seed_runs=[(101, pred_dir, g_json)],
        full_bare_map=None,
        relaxer=rx_wt,
    )
    assert sc["relax_backend"] == "openmm_glycam"
    assert seen_struct_paths[-1] == sdir / "model_relaxed.cif"
    assert (sdir / "model_relaxed.cif").exists()

    # C. wt174 CLI parser supports --relax (default ON) and --no-relax
    seen_flags: list[bool] = []
    monkeypatch.setattr(
        wt174,
        "score_wt_n174_outputs",
        lambda *, out_dir, prod_dir, full_bare_cif, include_full_gal3c_wt, relax: (
            seen_flags.append(bool(relax)) or {"status": "OK", "relax": relax}
        ),
    )
    assert wt174.main(["--score-only"]) == 0
    assert wt174.main(["--score-only", "--no-relax"]) == 0
    assert seen_flags == [True, False]

    # D. optA scorer passes relaxed CIF to both glyco & stalk scoring
    seen_stalk_cifs: list[Path] = []
    monkeypatch.setattr(
        opta_scorer,
        "score_holo_stalk_packing",
        lambda *, cif_path, confidences_json, cc_start_idx0, cc_len, expected_orientation, binder_chains: (
            seen_stalk_cifs.append(Path(cif_path))
            or {
                "stalk_packed": True,
                "tip_splay_A": 1.0,
                "stalk_ipsae_min": 0.7,
                "stalk_ipsae_pae_only_min": 0.7,
                "stalk_mean_pae_max_A": 2.0,
                "stalk_base_pae_max_A": 2.0,
                "stalk_plddt_min": 90.0,
                "stalk_helix_frac_min": 0.95,
                "stalk_orientation_obs": expected_orientation,
                "stalk_h1_parallel_dot_min": 0.99,
                "stalk_h2_parallel_dot_min": 0.99,
                "stalk_intra_h1_h2_dot_mean": 0.99,
                "stalk_n_term_ca_mean_A": 10.0,
                "stalk_n_term_ca_asym_A": 0.2,
                "stalk_c_term_ca_mean_A": 10.0,
                "stalk_c_term_ca_asym_A": 0.2,
                "stalk_reject_reasons": [],
            }
        ),
    )
    opta_cand = {
        "cand_id": "optA_c1",
        "head_id": "104_m01",
        "stalk_id": "cctri5h_mcmc1",
        "topology": "head_n_stalk_c",
        "subunit_len": 160,
    }
    _row, det = opta_scorer._score_seed_runs_holo(
        cand=opta_cand,
        seed_runs=[(101, pred_dir, g_json)],
        full_bare_map=None,
        relax=True,
        relaxer=rx_wt,
    )
    assert Path(det["scored_cif"]) == sdir / "model_relaxed.cif"
    assert seen_stalk_cifs[-1] == sdir / "model_relaxed.cif"
