from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
GLYCO_SCRIPTS = REPO_ROOT / "glyco_binders" / "scripts"
if str(GLYCO_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(GLYCO_SCRIPTS))

import run_fixed_head_trimer_design as fht  # noqa: E402
import score_fixed_head_stage2_s1_5h as s1_5h  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402


def _write_synthetic_multimer_cif(
    path: Path,
    seq: str,
    chains: Sequence[str],
    *,
    splay_tip_A: float = 0.0,
    asym_c: float = 0.0,
) -> None:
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
        "A": "ALA", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
        "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "N": "ASN",
        "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR",
        "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    atom_id = 1
    n_res = len(seq)
    cc_start = n_res - 40
    for c_idx, cid in enumerate(chains):
        ang = 2.0 * math.pi * c_idx / max(2, len(chains))
        for ri, aa1 in enumerate(seq):
            res3 = aa1_to_3.get(aa1, "ALA")
            if ri < cc_start:
                r = 12.0
                z = -float(cc_start - ri) * 1.5
            else:
                frac = float(ri - cc_start) / 39.0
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


def _write_af3_dir(
    pdir: Path,
    seq: str,
    chains: Sequence[str],
    *,
    splay_tip_A: float,
    pae_val: float,
    iptm: float,
) -> None:
    pdir.mkdir(parents=True, exist_ok=True)
    jname = pdir.name
    cif_p = pdir / f"{jname}_model.cif"
    _write_synthetic_multimer_cif(cif_p, seq, chains, splay_tip_A=splay_tip_A)
    cp_iptm = [[1.0 if i == j else iptm for j in range(len(chains))] for i in range(len(chains))]
    summ_txt = json.dumps({"ranking_score": iptm + 0.05, "ptm": 0.85, "iptm": iptm, "chain_pair_iptm": cp_iptm})
    (pdir / f"{jname}_summary_confidences.json").write_text(summ_txt, encoding="utf-8")
    n_tok = len(chains) * len(seq)
    tok_cids = [c for c in chains for _ in range(len(seq))]
    pae = np.full((n_tok, n_tok), pae_val, dtype=float)
    np.fill_diagonal(pae, 0.5)
    conf_txt = json.dumps({"pae": pae.tolist(), "token_chain_ids": tok_cids, "token_plddts": [0.92] * n_tok})
    (pdir / f"{jname}_confidences.json").write_text(conf_txt, encoding="utf-8")
    sdir = pdir / "seed-101_sample-0"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "model.cif").write_text(cif_p.read_text(encoding="utf-8"), encoding="utf-8")
    (sdir / "summary_confidences.json").write_text(summ_txt, encoding="utf-8")
    (sdir / "confidences.json").write_text(conf_txt, encoding="utf-8")


def test_score_stage2_s1_5h_strict_gate_and_exclusion(tmp_path: Path, monkeypatch: Any) -> None:
    out_dir = tmp_path / "fht_run"
    colab_root = out_dir / "stage2_s1_5h_af3_out_colab"
    stalk_5h = "GEIAAIKQEIAAIKKENAAIKWEIAAIKQEIAAIKQEIAA"  # 40 aa
    seq_bb06 = fht.HEAD_104_M01_SEQ + "ERKAADEAAGKG" + stalk_5h
    seq_bb16 = fht.HEAD_104_M01_SEQ + "ERAAAGAADITSGA" + stalk_5h

    manifest = {
        "constructs": [
            {
                "cand_id": "s1_elbow_10_14_bb06_sol02_hbnet5h",
                "base_cand_id": "s1_elbow_10_14_bb06_sol02",
                "stalk_short": "hbnet5h",
                "stalk_id": "hbnet_cctri_5h_n18",
                "stalk_len": 40,
                "subunit_len": len(seq_bb06),
                "sequence": seq_bb06,
            },
            {
                "cand_id": "s1_elbow_10_14_bb16_sol02_hbnet5h",
                "base_cand_id": "s1_elbow_10_14_bb16_sol02",
                "stalk_short": "hbnet5h",
                "stalk_id": "hbnet_cctri_5h_n18",
                "stalk_len": 40,
                "subunit_len": len(seq_bb16),
                "sequence": seq_bb16,
            },
        ]
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage2_s1_5h_enqueue_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Apo 3x & Apo 2x & Holo placeholders
    holo_in = out_dir / "af3_ready" / "stage2_s1_5h" / "holo_n624_a3g3f"
    holo_in.mkdir(parents=True, exist_ok=True)
    for cid, seq in (
        ("s1_elbow_10_14_bb06_sol02_hbnet5h", seq_bb06),
        ("s1_elbow_10_14_bb16_sol02_hbnet5h", seq_bb16),
    ):
        _write_af3_dir(
            colab_root / "fht_s1_5h_apo3x_s01" / "val_af3" / f"{cid}_apo_3x_s101",
            seq, ("A", "B", "C"), splay_tip_A=0.2, pae_val=2.5, iptm=0.82,
        )
        _write_af3_dir(
            colab_root / "fht_s1_5h_apo2x_s01" / "val_af3" / f"{cid}_apo_2x_s101",
            seq, ("A", "B"), splay_tip_A=0.2, pae_val=15.0, iptm=0.22,
        )
        _write_af3_dir(
            colab_root / "fht_s1_5h_holo_s01" / "val_af3" / f"{cid}_pos_n624_a3g3f_s101",
            seq, ("B", "C", "D"), splay_tip_A=0.3, pae_val=2.0, iptm=0.80,
        )
        (holo_in / f"{cid}_pos_n624_a3g3f_s101.json").write_text("{}", encoding="utf-8")

    # Mock full_bare and _score_seed_runs_holo with exact kwarg signatures
    fb_cif = tmp_path / "full_bare.cif"
    _write_synthetic_multimer_cif(fb_cif, "AAAA", ("A",), splay_tip_A=0.0)
    monkeypatch.setattr(w14, "resolve_full_bare_cif", lambda full_bare_cif=None: fb_cif)
    monkeypatch.setattr(
        s1_5h.structure,
        "load_full_bare_steric_map",
        lambda ref_cif, s4_range=(549, 632), exclude_ranges=((549, 632), (630, 669)), chain_id="A": None,
    )

    def _fake_holo_scorer(
        *,
        cand: Mapping[str, Any],
        seed_runs: Sequence[tuple[int, Path, Path]],
        full_bare_map: Any,
        max_bond_len_A: float = 2.2,
        relax: bool = True,
        relaxer: Any = None,
        head_pose_ref_cif: Path | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert int(cand["cc_len"]) == 40
        pdir = seed_runs[0][1]
        cif_p = pdir / f"{pdir.name}_model.cif"
        row = {
            "cand_id": cand["cand_id"],
            "optA_holo_pass": True,
            "intact": True,
            "n_intact_samples": 5,
            "n_samples_inspected": 5,
            "best_seed": 101,
            "best_sample": "seed-101_sample-0",
            "n_gals_engaged": 3,
            "ch_pi_trp_tyr_gal": 3,
            "o4_hbond_ok": True,
            "core_fuc_c45": 0,
            "full_bare_clash_3A": 0,
            "severe_clashes_18A": 0,
            "tip_splay_A": 0.4,
            "c3_perm_rmsd_A": 0.8,
            "stalk_mean_pae_max_A": 2.4,
            "stalk_plddt_min": 91.0,
            "stalk_ipsae_pae_only_min": 0.85,
            "stalk_ipsae_min": 0.84,
            "gal_iptm_mean": 0.61,
            "per_gal_iptm_L": 0.62,
            "per_gal_iptm_M": 0.60,
            "per_gal_iptm_N": 0.61,
            "head_pose_rmsd_A": 0.9,
            "head_pose_max_rot_deg": 4.2,
            "head_rotated": False,
            "sushi4_polar_bsa_A2": 120.0,
            "sushi4_hyd_bsa_A2": 0.0,
            "reject_reasons": "",
        }
        return row, {"scored_cif": str(cif_p)}

    monkeypatch.setattr(opta_sc, "_score_seed_runs_holo", _fake_holo_scorer)

    res = s1_5h.score_stage2_s1_5h_all(
        out_dir=out_dir,
        ref_cif=tmp_path / "missing_ref.cif",
        pse_dest_dir=tmp_path / "pse_dest",
        relax=False,
        render_pse=False,
    )
    assert res["n_constructs"] == 2
    assert res["n_strict_pass"] == 1
    assert res["strict_pass_cand_ids"] == ["s1_elbow_10_14_bb06_sol02_hbnet5h"]
    assert res["recommended_cluster_rep"] == "s1_elbow_10_14_bb06_sol02_hbnet5h"

    with Path(res["summary_tsv"]).open(encoding="utf-8", newline="") as fh:
        by_id = {r["cand_id"]: r for r in csv.DictReader(fh, delimiter="\t")}
    assert by_id["s1_elbow_10_14_bb06_sol02_hbnet5h"]["strict_pass"] == "True"
    assert by_id["s1_elbow_10_14_bb16_sol02_hbnet5h"]["promo_eligible"] == "False"
    assert by_id["s1_elbow_10_14_bb16_sol02_hbnet5h"]["strict_pass"] == "False"
    assert float(by_id["s1_elbow_10_14_bb06_sol02_hbnet5h"]["delta_iptm_3x_minus_2x"]) > 0.5
