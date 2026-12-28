"""CPU-only unit tests for Wave 12 W11-48 template-fixed 1AFB calibration builder."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))

import prep_wave12_1afb_template_cal as cal  # noqa: E402
from af3_hall import predictor  # noqa: E402


def test_prep_wave12_1afb_template_cal_isolated_dir_and_schema(tmp_path: Path) -> None:
    if not (cal.DEFAULT_SUSHI45_MSA_JSON.exists() and cal.DEFAULT_1AFB_CIF.exists()):
        pytest.skip("Local Sushi4-5 MSA JSON or 1AFB.cif not present")

    out_dir = tmp_path / "wave12_1afb_template_cal"
    colab_l4 = out_dir / "colab_l4"
    colab_l4.mkdir(parents=True)
    # Plant a non-AF3 stale file to verify strict colab_l4 isolation cleanup
    (colab_l4 / "stale_manifest.txt").write_text("should be removed\n", encoding="utf-8")

    manifest = cal.prep_wave12_1afb_template_cal(out_dir=out_dir, seed=101)
    assert manifest["status"] == "WAVE12_1AFB_TEMPLATE_CAL_READY"
    assert manifest["sushi45_len"] == 178
    assert manifest["sushi45_msa_seqs"] >= 100
    assert manifest["native_1afb_len"] == 154
    assert abs(manifest["native_1afb_cis_pro186_omega_deg"]) < 30.0

    # Strictly 3 AF3 JSON files and ZERO non-AF3 files inside colab_l4/!
    entries = sorted(colab_l4.iterdir(), key=lambda p: p.name)
    assert len(entries) == 3
    assert all(p.is_file() and p.suffix == ".json" for p in entries)
    assert not (colab_l4 / "stale_manifest.txt").exists()
    # Manifest lives OUTSIDE colab_l4/
    assert (out_dir / "prep_wave12_1afb_template_cal_manifest.json").is_file()

    by_ca: dict[int, dict] = {}
    for jp in entries:
        pl = json.loads(jp.read_text(encoding="utf-8"))
        assert pl["dialect"] == "alphafold3" and pl["version"] == 1
        assert pl["modelSeeds"] == [101]
        n_tok = cal.estimate_af3_tokens(pl)
        assert n_tok <= 512

        seqs = pl["sequences"]
        prot_a = seqs[0]["protein"]
        prot_b = seqs[1]["protein"]
        assert prot_a["id"] == "A" and len(prot_a["sequence"]) == 178
        assert prot_a["sequence"][50:53] == "NGT"
        assert prot_a["pairedMsa"] == "" and prot_a["templates"] == []
        a_recs = predictor.parse_a3m(prot_a["unpairedMsa"])
        assert len(a_recs) >= 100 and a_recs[0][1] == prot_a["sequence"]

        # Chain B (native 1AFB) carries single-chain 1AFB mmCIF template with 0..153 mapping & release_date <= 2021-09-30
        assert prot_b["id"] == "B" and len(prot_b["sequence"]) == 154
        assert prot_b["pairedMsa"] == ""
        assert len(prot_b["templates"]) == 1
        tpl = prot_b["templates"][0]
        assert tpl["queryIndices"] == list(range(154))
        assert tpl["templateIndices"] == list(range(154))
        mmcif = tpl["mmcif"]
        assert "data_1AFB" in mmcif
        assert "1996-04-03" in mmcif
        assert "_struct_asym.id" in mmcif
        assert "_pdbx_poly_seq_scheme.asym_id" in mmcif
        assert "_exptl.method" in mmcif
        # Single chain only in template mmCIF (chain B/C absent)
        atom_chains = {
            ln.split()[6] for ln in mmcif.splitlines() if ln.startswith("ATOM ")
        }
        assert atom_chains == {"A"}

        # A3G3F glycan (12 sugars C..N) anchored at A:51 ND2
        ligs = [e["ligand"] for e in seqs if "ligand" in e]
        ca_ligs = [lg for lg in ligs if lg["ccdCodes"] == ["CA"]]
        sugar_ligs = [lg for lg in ligs if lg["ccdCodes"] != ["CA"]]
        assert len(sugar_ligs) == 12
        assert (["A", 51, "ND2"] in [p[0] for p in pl["bondedAtomPairs"]])
        by_ca[len(ca_ligs)] = pl

    assert sorted(by_ca.keys()) == [0, 1, 2]
    assert cal.estimate_af3_tokens(by_ca[2]) == 480
    assert cal.estimate_af3_tokens(by_ca[1]) == 479
    assert cal.estimate_af3_tokens(by_ca[0]) == 478
