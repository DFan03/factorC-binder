"""Unit tests for glyco_binders.scripts.score_step_a_stalk_af3."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glyco_binders.scripts import score_step_a_stalk_af3 as ssa  # noqa: E402


def _write_synthetic_af3_dir(
    root: Path,
    cand_id: str,
    oligomer: str,
    seed: int,
    n_res: int = 24,
    iptm_val: float = 0.85,
    pae_val: float = 1.5,
    hairpin: bool = False,
) -> Path:
    n_chains = 3 if oligomer == "3x" else 2
    cids = ("A", "B", "C")[:n_chains]
    run_name = f"{cand_id}_step_a_stalk_{oligomer}_s{seed}"
    d = root / run_name
    d.mkdir(parents=True, exist_ok=True)

    # Minimal mmCIF with CA + CB atoms on a C3 ring (radius 6 A)
    cif_lines = [
        "data_test",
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
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
    ]
    atom_id = 1
    atom_cids: list[str] = []
    atom_plddts: list[float] = []
    tok_cids: list[str] = []
    for ci, cid in enumerate(cids):
        ang = 2.0 * np.pi * ci / 3.0
        cx_0, cy_0 = 5.0 * np.cos(ang), 5.0 * np.sin(ang)
        for ri in range(1, n_res + 1):
            if hairpin and ri > n_res // 2:
                z = float((n_res - ri) * 1.5)
                rx, ry = 1.3 * cx_0, 1.3 * cy_0
            else:
                z = float((ri - 1) * 1.5)
                rx, ry = cx_0, cy_0
            cif_lines.append(
                f"ATOM {atom_id} C CA ALA {cid} {ri} {rx:.3f} {ry:.3f} {z:.3f} {cid} {ri}"
            )
            atom_id += 1
            atom_cids.append(cid)
            atom_plddts.append(92.0)
            tok_cids.append(cid)
    (d / f"{run_name}_model.cif").write_text("\n".join(cif_lines) + "\n", encoding="utf-8")

    n_tok = len(tok_cids)
    pae = np.full((n_tok, n_tok), pae_val, dtype=float)
    np.fill_diagonal(pae, 0.5)
    (d / f"{run_name}_confidences.json").write_text(
        json.dumps(
            {
                "atom_chain_ids": atom_cids,
                "atom_plddts": atom_plddts,
                "token_chain_ids": tok_cids,
                "pae": pae.tolist(),
            }
        ),
        encoding="utf-8",
    )

    cp = [[0.9 if i == j else iptm_val for j in range(n_chains)] for i in range(n_chains)]
    (d / f"{run_name}_summary_confidences.json").write_text(
        json.dumps(
            {
                "chain_pair_iptm": cp,
                "iptm": iptm_val,
                "ptm": iptm_val + 0.02,
                "ranking_score": iptm_val + 0.01,
            }
        ),
        encoding="utf-8",
    )
    return d


def test_score_step_a_directory_parallel_and_hairpin(tmp_path: Path) -> None:
    val_dir = tmp_path / "val_af3"
    _write_synthetic_af3_dir(val_dir, "stalk_a", "3x", 101, iptm_val=0.88, pae_val=0.8, hairpin=False)
    _write_synthetic_af3_dir(val_dir, "stalk_a", "2x", 101, iptm_val=0.31, pae_val=16.0, hairpin=False)
    _write_synthetic_af3_dir(val_dir, "hairpin_b", "3x", 101, iptm_val=0.90, pae_val=2.0, hairpin=True)
    _write_synthetic_af3_dir(val_dir, "hairpin_b", "2x", 101, iptm_val=0.40, pae_val=14.0, hairpin=True)

    out_tsv = tmp_path / "summary.tsv"
    rows = ssa.score_step_a_directory(val_dir, out_tsv, ref_pdb_dir=None)
    assert len(rows) == 4
    assert out_tsv.exists()

    with out_tsv.open("r", encoding="utf-8") as fh:
        tsv_rows = list(csv.DictReader(fh, delimiter="\t"))
    by_name = {(r["cand_id"], r["oligomer"]): r for r in tsv_rows}

    sa3 = by_name[("stalk_a", "3x")]
    assert sa3["orientation_class"] == "PARALLEL_C3"
    assert sa3["parallel_ok"] == "True"
    assert sa3["single_helix_parallel_ok"] == "True"
    assert float(sa3["delta_iptm_3x_minus_2x"]) > 0.5
    assert float(sa3["delta_ipsae_3x_minus_2x"]) > 0.3

    hb3 = by_name[("hairpin_b", "3x")]
    assert hb3["orientation_class"] == "HAIRPIN_C3_PARALLEL"
    assert hb3["parallel_ok"] == "True"
    assert hb3["single_helix_parallel_ok"] == "False"
