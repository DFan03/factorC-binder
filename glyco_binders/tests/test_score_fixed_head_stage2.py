from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS))

import run_fixed_head_trimer_design as fht  # noqa: E402
import score_fixed_head_stage2 as s2_fht  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402


def _write_synthetic_trimer_cif(path: Path, seq: str, *, splay_tip_A: float = 0.0, asym_c: float = 0.0) -> None:
    """Write a minimal C3-symmetric (or distorted) 3-chain CA/backbone/CB mmCIF for testing."""
    lines = [
        "data_test",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aa1_to_3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    atom_id = 1
    n_res = len(seq)
    cc_start = n_res - 30
    for c_idx, cid in enumerate(("A", "B", "C")):
        ang = 2.0 * math.pi * c_idx / 3.0
        for ri, aa1 in enumerate(seq):
            res3 = aa1_to_3.get(aa1, "ALA")
            if ri < cc_start:
                r = 12.0
                z = -float(cc_start - ri) * 1.5
            else:
                frac = float(ri - cc_start) / 29.0
                r = 6.0 + splay_tip_A * frac
                z = float(ri - cc_start) * 1.5
            dx = asym_c if (cid == "C" and ri >= cc_start) else 0.0
            ca_x = r * math.cos(ang) + dx
            ca_y = r * math.sin(ang)
            ca_z = z
            for aname, off in (
                ("N", (-0.8, 0.0, -0.5)),
                ("CA", (0.0, 0.0, 0.0)),
                ("C", (0.8, 0.0, 0.5)),
                ("O", (1.2, 0.5, 0.5)),
            ):
                x, y, zz = ca_x + off[0], ca_y + off[1], ca_z + off[2]
                lines.append(
                    f"ATOM {atom_id} {aname[0]} {aname} . {res3} {cid} 1 {ri + 1} ? "
                    f"{x:.3f} {y:.3f} {zz:.3f} 1.00 90.00 ? {ri + 1} {res3} {cid} {aname} 1"
                )
                atom_id += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_resolve_stalk_span_fixed_head_override() -> None:
    sp = opta_sc.resolve_stalk_span(
        {
            "cand_id": "s1_test",
            "stalk_id": "cctri_30_rfd4",
            "topology": "head_n_stalk_c",
            "cc_start_idx0": 94,
            "cc_len": 30,
            "expected_orientation": "PARALLEL_C3",
        }
    )
    assert sp == {"cc_start_idx0": 94, "cc_len": 30, "expected_orientation": "PARALLEL_C3"}


def test_score_stage2_apo3x_pass_and_fail(tmp_path: Path) -> None:
    out_dir = tmp_path / "fht_run"
    val_dir = out_dir / "stage2_cctri_af3_out_colab" / "fht_stage2_apo3x_w1_s01" / "val_af3"

    seq_ok = fht.HEAD_104_M01_SEQ + "EREAAGAADASLGA" + "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQG"
    seq_bad = fht.HEAD_104_M01_SEQ + "ERKAADEAAGKG" + "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQG"

    for cid, seq, splay, asym, pae_val in (
        ("s1_elbow_10_14_bb03_sol01", seq_ok, 0.2, 0.0, 2.5),
        ("s1_elbow_10_14_bb06_sol02", seq_bad, 7.5, 8.0, 9.5),
    ):
        jname = f"{cid}_with_cctri_apo_3x_s101"
        pdir = val_dir / jname
        pdir.mkdir(parents=True, exist_ok=True)
        cif_p = pdir / f"{jname}_model.cif"
        _write_synthetic_trimer_cif(cif_p, seq, splay_tip_A=splay, asym_c=asym)
        summ_txt = json.dumps({"ranking_score": 0.85, "ptm": 0.82, "iptm": 0.78})
        (pdir / f"{jname}_summary_confidences.json").write_text(summ_txt, encoding="utf-8")
        n_tok = 3 * len(seq)
        tok_cids = ["A"] * len(seq) + ["B"] * len(seq) + ["C"] * len(seq)
        pae = np.full((n_tok, n_tok), pae_val, dtype=float)
        np.fill_diagonal(pae, 0.5)
        conf_txt = json.dumps(
            {
                "pae": pae.tolist(),
                "token_chain_ids": tok_cids,
                "token_plddts": [0.91] * n_tok,
            }
        )
        (pdir / f"{jname}_confidences.json").write_text(conf_txt, encoding="utf-8")
        sdir = pdir / "seed-101_sample-0"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "model.cif").write_text(cif_p.read_text(encoding="utf-8"), encoding="utf-8")
        (sdir / "summary_confidences.json").write_text(summ_txt, encoding="utf-8")
        (sdir / "confidences.json").write_text(conf_txt, encoding="utf-8")

    res = s2_fht.score_stage2_all(
        out_dir=out_dir,
        ref_cif=tmp_path / "missing_ref.cif",
        pse_dest_dir=tmp_path / "pse_dest",
        render_pse=False,
    )
    assert res["n_apo3x_scored"] == 2
    assert res["n_apo3x_pass"] == 1
    assert res["apo3x_passing_cand_ids"] == ["s1_elbow_10_14_bb03_sol01"]

    tsv_path = Path(res["summary_tsv"])
    assert tsv_path.is_file()
    with tsv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    by_id = {r["cand_id"]: r for r in rows}
    assert by_id["s1_elbow_10_14_bb03_sol01"]["apo3x_pass"] == "True"
    assert float(by_id["s1_elbow_10_14_bb03_sol01"]["apo3x_stalk_com_dist_max_A"]) < 16.0
    assert by_id["s1_elbow_10_14_bb06_sol02"]["apo3x_pass"] == "False"
    assert "tip_splay=" in by_id["s1_elbow_10_14_bb06_sol02"]["apo3x_reject_reasons"]
    assert "stalk_mean_pae_max=" in by_id["s1_elbow_10_14_bb06_sol02"]["apo3x_reject_reasons"]
