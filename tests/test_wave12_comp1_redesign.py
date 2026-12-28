"""CPU-only unit tests for W11-33 backbone-only pre-MPNN clash fix and Wave 12 comp1 redesign helper."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "glyco_binders" / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hallucination"))

import run_wave11_optionC_colab as optc  # noqa: E402
import run_wave12_comp1_redesign as rd  # noqa: E402
from af3_hall import structure  # noqa: E402


def test_w11_33_backbone_only_clash_passes_optc_composite_029() -> None:
    """W11-33: optc_composite_029.cif passes N,CA,C,O,CB clash check (0 clashes <= 2.5 A), whereas placeholder sidechains falsely fail."""
    cif_029 = rd.DEFAULT_COMP1_BB_DIR / "optc_composite_029.cif"
    fb_cif = rd.DEFAULT_LOCAL_FULL_BARE_CIF
    if not cif_029.exists() or not fb_cif.exists():
        pytest.skip("comp1 optc_composite_029.cif or local full_bare_model.cif not present")

    smap = structure.load_full_bare_steric_map(
        fb_cif, s4_range=optc.S4_ALIGN_RANGE, exclude_ranges=((549, 726),)
    )
    cx = structure.load_structure(cif_029, target_chain="A", binder_chain="B")
    g_chains = {k: v for k, v in cx.glycan_chains.items() if k in optc.NONROOT_SUGAR_CHAINS or k == "C"}

    # Pre-MPNN default (backbone_only_clash=True): 0 clashes < 2.5 A -> composite_pass!
    res_bb = optc.score_optionc_composite_backbone(cx.binder, cx.target, g_chains, full_bare_map=smap)
    assert res_bb["backbone_only_clash"] is True
    assert res_bb["sugar_clash_25A"] == 0
    assert res_bb["min_dist_a3g3f_A"] >= 2.5
    assert res_bb["full_bare_clash_atoms"] == 0
    assert res_bb["pass_mode"] == "composite_pass"

    # Post-MPNN/all-atom mode (backbone_only_clash=False): RFD4 placeholder sidechains falsely trigger clashes!
    res_all = optc.score_optionc_composite_backbone(
        cx.binder, cx.target, g_chains, full_bare_map=smap, backbone_only_clash=False
    )
    assert res_all["backbone_only_clash"] is False
    assert res_all["sugar_clash_25A"] > 0
    assert res_all["pass_mode"] == "reject"


def test_comp1_redesign_mpnn_cmd_and_packed_clash_scorer(tmp_path: Path) -> None:
    cmd = rd.build_comp1_redesign_mpnn_cmd(
        mpnn_py="/env/mpnn/bin/python",
        pdb_path="/tmp/optc_composite_029.pdb",
        out_folder="/tmp/out_029",
        binder_len=119,
        seed=123,
        n_samples=16,
    )
    assert cmd[cmd.index("--model_type") + 1] == "ligand_mpnn"
    assert cmd[cmd.index("--ligand_mpnn_use_atom_context") + 1] == "1"
    assert cmd[cmd.index("--ligand_mpnn_use_side_chain_context") + 1] == "1"
    assert cmd[cmd.index("--omit_AA") + 1] == "CP"
    assert cmd[cmd.index("--bias_AA") + 1] == "C:-100,P:-100,N:-2.5,W:1.5,Y:1.0,A:-0.4"
    assert cmd[cmd.index("--pack_side_chains") + 1] == "1"
    assert int(cmd[cmd.index("--number_of_batches") + 1]) * int(cmd[cmd.index("--batch_size") + 1]) == 16

    # Verify all-atom post-packing sugar clash scorer detects a 2.0 A sidechain clash
    pdb_p = tmp_path / "packed_clash.pdb"
    pdb_p.write_text(
        "ATOM      1  CD1 TRP B   1       0.000   0.000   0.000  1.00 20.00           C\n"
        "HETATM    2  C1  NAG D   1       2.000   0.000   0.000  1.00 20.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    cl = rd.score_packed_all_atom_sugar_clashes(pdb_p)
    assert cl["packed_clash_22A"] == 1
    assert cl["packed_clash_25A"] == 1
    assert cl["packed_min_dist_sugar_A"] == pytest.approx(2.0, abs=1e-3)


def test_comp1_redesign_dry_check_local() -> None:
    if not (rd.DEFAULT_COMP1_BB_DIR / "optc_composite_029.cif").exists():
        pytest.skip("comp1 backbones not present locally")
    args = argparse.Namespace(
        comp1_dir=rd.DEFAULT_COMP1_BB_DIR,
        backbones=list(rd.DEFAULT_BACKBONES),
        n_seqs=16,
        temperature=0.15,
        seed=20261209,
        full_bare_cif=rd.DEFAULT_LOCAL_FULL_BARE_CIF,
        mpnn_py=rd.DEFAULT_MPNN_PY,
        lig_mpnn_ckpt=rd.DEFAULT_LIG_MPNN_CKPT,
        sc_mpnn_ckpt=rd.DEFAULT_SC_MPNN_CKPT,
    )
    rep = rd.run_dry_check(args)
    assert rep["status"] == "WAVE12_COMP1_REDESIGN_DRY_CHECK_PASS"
    assert rep["n_backbones"] == 3
    assert rep["total_seqs_planned"] == 48
    bb029 = next(b for b in rep["backbones"] if b["bb_id"] == "optc_composite_029")
    assert bb029["bb_sugar_clash_25A"] == 0
    assert bb029["all_atom_placeholder_clash_25A"] > 0
    assert bb029["pass_mode_w11_33"] == "composite_pass"
