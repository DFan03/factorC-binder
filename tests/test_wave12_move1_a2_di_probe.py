"""CPU-only unit tests for Wave 12 Move 1 (Control A + A2_step26 x 099_R2 DI/Linear Probe)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import run_wave12_move1_a2_di_probe as m1  # noqa: E402
from af3_hall import proposals  # noqa: E402


def test_constructs_hygiene_no_gs_linkers_and_exact_domain_reconstruction() -> None:
    constructs = m1.build_wave12_move1_constructs()
    assert len(constructs) == 4
    cids = [c["construct_id"] for c in constructs]
    assert cids == ["DI_A2cut27_099", "DI_A2cut75_099", "DI_A2cut98_099", "LIN_099_EAAAK_A2"]

    for c in constructs:
        seq = c["sequence"]
        assert c["hygiene_000"] == "0/0/0"
        assert proposals.cp_count(seq) == 0
        assert proposals.sequon_count(seq) == 0
        for lk in c["linkers"]:
            assert "GS" not in lk and "SG" not in lk
            assert 2 <= len(lk) <= 5
        # Reconstruct M1 and M2 directly from 1-based inclusive ranges
        m1_recon = "".join(seq[lo - 1 : hi] for lo, hi in c["m1_ranges_1based"])
        m2_recon = "".join(seq[lo - 1 : hi] for lo, hi in c["m2_ranges_1based"])
        assert m1_recon == m1.A2_STEP26_SEQ
        assert m2_recon == m1.M2_099_R2_SEQ
        assert c["a2_d_nc_A"] == pytest.approx(8.94)
        assert c["m2_099_d_nc_A"] > 14.0


def test_prepare_template_mmcif_and_control_a_json(tmp_path: Path) -> None:
    cif_p = tmp_path / "full_bare_mock.cif"
    cif_p.write_text(
        "# comment header line 1\n"
        "# comment header line 2\n"
        "data_full_bare\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "ATOM\n",
        encoding="utf-8",
    )
    patched = m1.prepare_af3_template_mmcif(cif_p, revision_date="2020-01-01")
    lines = patched.splitlines()
    data_i = lines.index("data_full_bare")
    assert "_pdbx_audit_revision_history.revision_date" in lines[data_i + 1 : data_i + 8]
    assert "1 2020-01-01" in lines[data_i + 1 : data_i + 8]

    # Idempotent if already present
    cif_p2 = tmp_path / "already_patched.cif"
    cif_p2.write_text(patched, encoding="utf-8")
    assert m1.prepare_af3_template_mmcif(cif_p2) == patched

    # Control A JSON exact schema: target N_MSA=1 + template, binder N_MSA=1, 12 sugars on N624 (mature pos 599)
    fake_t = "A" * 598 + "NGT" + "A" * (994 - 601)
    assert len(fake_t) == 994
    pl = m1.build_control_a_template_af3_json(
        name="control_a_test",
        target_seq=fake_t,
        target_template_mmcif=patched,
        binder_seq=m1.A2_STEP26_SEQ,
        seed=101,
    )
    prots = [e["protein"] for e in pl["sequences"] if "protein" in e]
    assert len(prots) == 2
    assert m1._count_a3m_seqs(prots[0]["unpairedMsa"]) == 1
    assert prots[0]["pairedMsa"] == ""
    assert len(prots[0]["templates"]) == 1
    assert prots[0]["templates"][0]["queryIndices"] == list(range(994))
    assert prots[0]["templates"][0]["templateIndices"] == list(range(994))
    assert m1._count_a3m_seqs(prots[1]["unpairedMsa"]) == 1
    assert prots[1]["pairedMsa"] == "" and prots[1]["templates"] == []
    assert len([e for e in pl["sequences"] if "ligand" in e]) == 12
    assert pl["bondedAtomPairs"][0][0] == ["A", 599, "ND2"]


def test_split_domain_scoring_discontinuous_di(tmp_path: Path) -> None:
    cif = tmp_path / "di_holo.cif"
    # Target A: resid 580 (Sushi4 549..611) at x=0, resid 675 (Sushi5_core 670..726) at x=10, resid 450 (CTLD 411..548) at x=50
    # Binder B: resids 1..2 (M1 seg1) near glycan C at x=20, resids 3..4 (M2) near Sushi4(x=0)/Sushi5(x=10), resid 5 (M1 seg2) near glycan C at x=21
    lines = [
        "data_di_holo",
        "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.auth_asym_id", "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 C CA ALA A 580 0.000 0.000 0.000 1",
        "ATOM 2 C CA ALA A 675 10.000 0.000 0.000 1",
        "ATOM 3 C CA ALA A 450 50.000 0.000 0.000 1",
        "ATOM 4 C CA ALA B 1 20.000 3.000 0.000 1",
        "ATOM 5 C CA ALA B 2 21.000 3.000 0.000 1",
        "ATOM 6 C CA ALA B 3 0.000 3.500 0.000 1",
        "ATOM 7 C CA ALA B 4 10.000 3.500 0.000 1",
        "ATOM 8 C CA ALA B 5 22.000 3.000 0.000 1",
        "HETATM 9 C C1 NAG C 1 21.000 0.000 0.000 1",
    ]
    cif.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = m1.score_split_domain_full994_holo(
        cif,
        m1_ranges_1based=[(1, 2), (5, 5)],
        m2_ranges_1based=[(3, 4)],
        has_n624_glycan=True,
    )
    assert res["m1_n624_c45"] == 3
    assert res["m2_n624_c45"] == 0
    assert res["m2_s4_c45"] == 1
    assert res["m2_s5_c45"] == 1
    assert res["ctld_c45"] == 0
    assert res["clash_22A"] == 0


def test_move1_dry_check_local() -> None:
    if not m1.DEFAULT_LOCAL_FULL_BARE_CIF.exists():
        pytest.skip("Local full_bare_model.cif not present")
    rep = m1.run_dry_check(
        full_bare_cif=m1.DEFAULT_LOCAL_FULL_BARE_CIF,
        full_bare_json=Path("/nonexistent/full_bare_data.json"),
        baseline_json=None,
    )
    assert rep["status"] == "WAVE12_MOVE1_DRY_CHECK_PASS"
    assert rep["n_constructs"] == 4
    assert rep["control_a_target_n_msa"] == 1
    assert rep["control_a_template_patched"] is True
    assert all(c["hygiene_000"] == "0/0/0" for c in rep["constructs"])
    assert all(c["homodimer_tokens"] <= 512 for c in rep["constructs"])

    # Verify b1.extract_decomposed_fusion_iptms interface used in Pass 2
    n_ch = 14  # A, B, C..N
    mat = [[0.0] * n_ch for _ in range(n_ch)]
    mat[0][1] = mat[1][0] = 0.25
    for k in range(2, n_ch):
        mat[1][k] = mat[k][1] = 0.60
    ip = m1.b1.extract_decomposed_fusion_iptms({"iptm": 0.45, "chain_pair_iptm": mat}, glycan_mode="n624")
    assert ip["overall_ipTM"] == pytest.approx(0.45)
    assert ip["prot_ipTM"] == pytest.approx(0.25)
    assert ip["m1_glyco_ipTM"] == pytest.approx(0.60)
