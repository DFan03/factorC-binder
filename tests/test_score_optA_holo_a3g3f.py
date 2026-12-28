"""CPU-only unit tests for Option A Holo A3G3F scorer (`score_optA_holo_a3g3f.py`)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import score_optA_holo_a3g3f as opta_sc  # noqa: E402


def _write_synthetic_c3_stalk_cif(
    path: Path,
    *,
    stalk_len: int,
    hairpin: bool = False,
    splay_A: float = 0.0,
    cc_start_idx0: int = 0,
    total_len: int | None = None,
    swap_bc_nonstalk: bool = False,
) -> int:
    """Write a synthetic C3 homotrimer mmCIF on chains A (target, 1 res) + B, C, D (binders) with ideal alpha-helix CA traces."""
    tot_len = total_len if total_len is not None else (cc_start_idx0 + stalk_len)
    lines = [
        f"data_{path.stem}",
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
        "_atom_site.pdbx_PDB_model_num",
        "ATOM 1 N CA . ASN A 1 1 ? 50.000 50.000 50.000 1.00 90.00 0 1 ASN A 1",
    ]
    aid = 2
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    r_helix = 2.3
    dphi = math.radians(100.0)

    def _template_coord(ri0: int) -> tuple[float, float, float]:
        if not (cc_start_idx0 <= ri0 < cc_start_idx0 + stalk_len):
            return 20.0 + 3.8 * ri0, 4.0, -15.0
        local_i = ri0 - cc_start_idx0
        if not hairpin:
            frac = float(local_i) / float(max(1, stalk_len - 1))
            radius = 6.5 + splay_A * frac
            z = 1.5 * local_i
            theta = 0.03 * local_i
            cx_h = radius * math.cos(theta)
            cy_h = radius * math.sin(theta)
            return cx_h + r_helix * math.cos(local_i * dphi), cy_h + r_helix * math.sin(local_i * dphi), z
        mid = stalk_len // 2
        if local_i < mid:
            frac = float(mid - local_i) / float(max(1, mid))
            radius = 7.5 + splay_A * frac
            z = 1.5 * (mid - local_i)
            cx_h = radius
            cy_h = 0.0
            return cx_h + r_helix * math.cos(local_i * dphi), cy_h + r_helix * math.sin(local_i * dphi), z
        k2 = local_i - mid
        frac = float(k2) / float(max(1, stalk_len - 1 - mid))
        radius = 11.0 + splay_A * frac
        z = 1.5 * k2
        theta = 0.35
        cx_h = radius * math.cos(theta)
        cy_h = radius * math.sin(theta)
        return cx_h + r_helix * math.cos(k2 * dphi), cy_h + r_helix * math.sin(k2 * dphi), z

    for c_idx, cid in enumerate(("B", "C", "D")):
        for ri0 in range(tot_len):
            res_id = ri0 + 1
            eff_idx = c_idx
            if swap_bc_nonstalk and not (cc_start_idx0 <= ri0 < cc_start_idx0 + stalk_len):
                if c_idx == 0:
                    eff_idx = 1
                elif c_idx == 1:
                    eff_idx = 0
            ang = angles[eff_idx]
            x0, y0, az = _template_coord(ri0)
            ax = x0 * math.cos(ang) - y0 * math.sin(ang)
            ay = x0 * math.sin(ang) + y0 * math.cos(ang)
            lines.append(
                f"ATOM {aid} C CA . ALA {cid} 1 {res_id} ? "
                f"{ax:.3f} {ay:.3f} {az:.3f} 1.00 92.00 0 {res_id} ALA {cid} 1"
            )
            aid += 1

    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return aid - 1


def _write_synthetic_confidences(path: Path, *, total_len: int, n_atoms: int, pae_inter: float = 2.5) -> None:
    """Write AF3 confidences.json for chains A (1 tok) + B, C, D (`total_len` toks each)."""
    tok_cids = ["A"] + ["B"] * total_len + ["C"] * total_len + ["D"] * total_len
    n_tok = len(tok_cids)
    pae = [[pae_inter for _ in range(n_tok)] for _ in range(n_tok)]
    for i in range(n_tok):
        for j in range(n_tok):
            if tok_cids[i] == tok_cids[j]:
                pae[i][j] = 1.0
    atom_plddts = [92.0] * n_atoms
    path.write_text(
        json.dumps({"token_chain_ids": tok_cids, "pae": pae, "atom_plddts": atom_plddts}),
        encoding="utf-8",
    )


def test_resolve_stalk_span_both_topologies() -> None:
    """Verify exact stalk start/length/orientation resolution for head_n_stalk_c and stalk_n_head_c."""
    boyken_seq = "A" * 85 + "AEAAK" + "G" * 80
    span_b = opta_sc.resolve_stalk_span(
        {
            "cand_id": "optA_104_m01_boyken_5izs_5l6hc3_1",
            "stalk_id": "boyken_5izs_5l6hc3_1",
            "topology": "stalk_n_head_c",
            "subunit_len": len(boyken_seq),
            "sequence": boyken_seq,
        }
    )
    assert span_b == {"cc_start_idx0": 0, "cc_len": 85, "expected_orientation": "HAIRPIN_C3_PARALLEL"}

    cctri_seq = "G" * 80 + "AEAAK" + "E" * 40
    span_c = opta_sc.resolve_stalk_span(
        {
            "cand_id": "optA_104_m01_cctri5h_mcmc1",
            "stalk_id": "cctri5h_mcmc1",
            "topology": "head_n_stalk_c",
            "subunit_len": len(cctri_seq),
            "sequence": cctri_seq,
        }
    )
    assert span_c == {"cc_start_idx0": 85, "cc_len": 40, "expected_orientation": "PARALLEL_C3"}


def test_score_holo_stalk_packing_parallel_and_hairpin(tmp_path: Path) -> None:
    """Verify real stalk packing & tip_splay scoring on synthetic C3 parallel and hairpin geometries."""
    # 1. Packed single-helix parallel C3 (40 aa stalk at offset 10)
    cif_par = tmp_path / "par_packed.cif"
    conf_par = tmp_path / "par_packed_conf.json"
    n_at = _write_synthetic_c3_stalk_cif(cif_par, stalk_len=40, hairpin=False, splay_A=0.2, cc_start_idx0=10, total_len=50)
    _write_synthetic_confidences(conf_par, total_len=50, n_atoms=n_at, pae_inter=2.2)

    ev_par = opta_sc.score_holo_stalk_packing(
        cif_path=cif_par,
        confidences_json=conf_par,
        cc_start_idx0=10,
        cc_len=40,
        expected_orientation="PARALLEL_C3",
    )
    assert ev_par["stalk_orientation_obs"] == "PARALLEL_C3"
    assert ev_par["tip_splay_A"] <= 1.0
    assert ev_par["stalk_mean_pae_max_A"] == pytest.approx(2.2, abs=0.05)
    assert ev_par["stalk_ipsae_pae_only_min"] > 0.35
    # With realistic core PAE 1.2 A, stalk_packed passes cleanly
    _write_synthetic_confidences(conf_par, total_len=50, n_atoms=n_at, pae_inter=1.2)
    ev_par_packed = opta_sc.score_holo_stalk_packing(
        cif_path=cif_par,
        confidences_json=conf_par,
        cc_start_idx0=10,
        cc_len=40,
        expected_orientation="PARALLEL_C3",
    )
    assert ev_par_packed["stalk_ipsae_pae_only_min"] > 0.65
    assert ev_par_packed["stalk_packed"] is True

    # 2. Splayed single-helix parallel C3 (tip_splay = 8.0 A > 3.0 A) -> fails stalk_packed
    cif_spl = tmp_path / "par_splayed.cif"
    conf_spl = tmp_path / "par_splayed_conf.json"
    n_at_s = _write_synthetic_c3_stalk_cif(cif_spl, stalk_len=40, hairpin=False, splay_A=8.0, cc_start_idx0=10, total_len=50)
    _write_synthetic_confidences(conf_spl, total_len=50, n_atoms=n_at_s, pae_inter=2.2)

    ev_spl = opta_sc.score_holo_stalk_packing(
        cif_path=cif_spl,
        confidences_json=conf_spl,
        cc_start_idx0=10,
        cc_len=40,
        expected_orientation="PARALLEL_C3",
    )
    assert ev_spl["tip_splay_A"] > 3.0
    assert ev_spl["stalk_packed"] is False
    assert any("tip_splay_A" in r for r in ev_spl["stalk_reject_reasons"])

    # 3. Packed 85-aa hairpin C3 (boyken_5izs_5l6hc3_1 at offset 0)
    cif_hp = tmp_path / "hp_packed.cif"
    conf_hp = tmp_path / "hp_packed_conf.json"
    n_at_h = _write_synthetic_c3_stalk_cif(cif_hp, stalk_len=85, hairpin=True, splay_A=0.2, cc_start_idx0=0, total_len=95)
    _write_synthetic_confidences(conf_hp, total_len=95, n_atoms=n_at_h, pae_inter=1.5)

    ev_hp = opta_sc.score_holo_stalk_packing(
        cif_path=cif_hp,
        confidences_json=conf_hp,
        cc_start_idx0=0,
        cc_len=85,
        expected_orientation="HAIRPIN_C3_PARALLEL",
    )
    assert ev_hp["stalk_orientation_obs"] == "HAIRPIN_C3_PARALLEL"
    assert ev_hp["tip_splay_A"] <= 1.0
    assert ev_hp["c3_perm_rmsd_A"] <= 0.1
    assert ev_hp["stalk_mean_pae_max_A"] == pytest.approx(1.5, abs=0.05)
    assert ev_hp["stalk_packed"] is True


def test_c3_perm_rmsd_rejects_domain_swap(tmp_path: Path) -> None:
    """Verify B<->C domain swap fails the c3_perm_rmsd <= 2.5 A gate even if stalk packing looks clean."""
    cif_swap = tmp_path / "hp_swap_bc.cif"
    conf_swap = tmp_path / "hp_swap_bc_conf.json"
    n_at = _write_synthetic_c3_stalk_cif(
        cif_swap,
        stalk_len=85,
        hairpin=True,
        splay_A=0.2,
        cc_start_idx0=0,
        total_len=110,
        swap_bc_nonstalk=True,
    )
    _write_synthetic_confidences(conf_swap, total_len=110, n_atoms=n_at, pae_inter=1.2)

    ev_swap = opta_sc.score_holo_stalk_packing(
        cif_path=cif_swap,
        confidences_json=conf_swap,
        cc_start_idx0=0,
        cc_len=85,
        expected_orientation="HAIRPIN_C3_PARALLEL",
    )
    assert ev_swap["c3_perm_rmsd_A"] > 2.5
    assert ev_swap["stalk_packed"] is False
    assert any("c3_perm_rmsd_A" in r for r in ev_swap["stalk_reject_reasons"])


def test_score_optA_holo_a3g3f_end_to_end_with_w11_58_rescue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify end-to-end pooling across 2 seeds, W11-58 broken-sample skip, and TSV outputs."""
    run_dir = tmp_path / "optA_run"
    in_dir = run_dir / "inputs" / "holo_a3g3f"
    shard_id = "optA_wt_upgraded_holo_a3g3f_s01"
    val_dir = run_dir / "af3_out_colab" / shard_id / "val_af3"
    in_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    seq_c1 = "G" * 10 + "AEAAK" + "E" * 40
    cand_id = "optA_104_m01_cctri5h_mcmc1"
    manifest = {
        "run_dir": str(run_dir),
        "n_constructs": 1,
        "seeds": [101, 202],
        "constructs": [
            {
                "cand_id": cand_id,
                "head_id": "104_m01",
                "stalk_id": "cctri5h_mcmc1",
                "topology": "head_n_stalk_c",
                "subunit_len": len(seq_c1),
                "sequence": seq_c1,
            }
        ],
    }
    (run_dir / "optA_wt_upgraded_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Minimal full_bare_cif for FullBareStericMap
    fb_cif = tmp_path / "full_bare.cif"
    fb_cif.write_text(
        "\n".join(
            [
                "data_fb",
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
                "_atom_site.pdbx_PDB_model_num",
                "ATOM 1 N CA . ALA A 1 100 ? 200.000 200.000 200.000 1.00 90.00 0 100 ALA A 1",
                "ATOM 2 N CA . ALA A 1 550 ? 210.000 200.000 200.000 1.00 90.00 0 550 ALA A 1",
                "ATOM 3 N CA . ALA A 1 551 ? 213.800 200.000 200.000 1.00 90.00 0 551 ALA A 1",
                "ATOM 4 N CA . ALA A 1 552 ? 217.600 200.000 200.000 1.00 90.00 0 552 ALA A 1",
                "#",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    def _emit_sample(pred_dir: Path, prefix: str, seed: int, sidx: int, rank_sc: float, nag_x: float) -> None:
        sname = f"seed-{seed}_sample-{sidx}"
        sdir = pred_dir / sname
        sdir.mkdir(parents=True, exist_ok=True)
        stem = f"{prefix}_{sname}"
        cif_p = sdir / f"{stem}_model.cif"
        n_at = _write_synthetic_c3_stalk_cif(
            cif_p, stalk_len=40, hairpin=False, splay_A=0.1, cc_start_idx0=15, total_len=len(seq_c1)
        )
        # Append a NAG chain E bonded to A:1 ND2 (actually CA at 50,50,50 -> put NAG C1 at 50+nag_x)
        txt = cif_p.read_text(encoding="utf-8").splitlines()
        assert txt[-1] == "#"
        txt = txt[:-1] + [
            f"ATOM {n_at + 1} N ND2 . ASN A 1 1 ? 50.000 50.000 50.000 1.00 90.00 0 1 ASN A 1",
            f"HETATM {n_at + 2} C C1 . NAG E 2 1 ? {50.0 + nag_x:.3f} 50.000 50.000 1.00 90.00 0 1 NAG E 1",
            "#",
        ]
        cif_p.write_text("\n".join(txt) + "\n", encoding="utf-8")
        (sdir / f"{stem}_summary_confidences.json").write_text(
            json.dumps({"ranking_score": rank_sc}), encoding="utf-8"
        )
        _write_synthetic_confidences(
            sdir / f"{stem}_confidences.json", total_len=len(seq_c1), n_atoms=n_at + 2, pae_inter=1.2
        )

    for seed in (101, 202):
        jname = f"{cand_id}_pos_n624_a3g3f_s{seed}"
        (in_dir / f"{jname}.json").write_text(
            json.dumps({"bondedAtomPairs": [[["A", 1, "ND2"], ["E", 1, "C1"]]]}),
            encoding="utf-8",
        )
        pdir = val_dir / jname.lower()
        if seed == 101:
            # sample-0 has highest ranking_score 0.95 but broken bond (8.0 A), sample-1 intact (1.45 A) at 0.85
            _emit_sample(pdir, jname.lower(), seed, 0, 0.95, 8.0)
            _emit_sample(pdir, jname.lower(), seed, 1, 0.85, 1.45)
        else:
            # seed 202 sample-0 intact at 0.91 -> must win across pooled 101+202!
            _emit_sample(pdir, jname.lower(), seed, 0, 0.91, 1.44)
            _emit_sample(pdir, jname.lower(), seed, 1, 0.82, 1.46)

    def _fake_score_wave16_complex_state(
        *,
        state_name: str,
        pred_dir: Path | None = None,
        struct_path: Path | None = None,
        summary_json: Path | dict[str, Any] | None = None,
        confidences_json: Path | dict[str, Any] | None = None,
        af3_json: Path | dict[str, Any] | None = None,
        binder_chains: tuple[str, ...] = ("B", "C", "D"),
        target_chain: str = "A",
        requires_sushi4_lock: bool = False,
        full_bare_map: Any = None,
        max_bond_len_A: float = 2.2,
    ) -> dict[str, Any]:
        return {
            "state_name": state_name,
            "n_gals_engaged_c45": 3,
            "ch_pi_trp_tyr_gal": 3,
            "o4_hbond_ok": True,
            "gal_iptm_mean": 0.742,
            "per_gal_iptm": {"L": 0.76, "M": 0.75, "N": 0.72},
            "min_gal_o34_dist_A": 2.75,
            "core_fuc_c45": 0,
            "core_cf_c45": 0,
            "full_bare_clash_3A": 0,
            "binder_target_iptm": 0.08,
            "sushi4_polar_bsa_A2": 12.0,
            "sushi4_hyd_bsa_A2": 0.0,
            "intact": True,
            "state_pass": True,
        }

    monkeypatch.setattr(opta_sc.w16, "score_wave16_complex_state", _fake_score_wave16_complex_state)

    out = opta_sc.score_optA_holo_a3g3f(run_dir=run_dir, full_bare_cif=fb_cif, relax=False)
    assert out["status"] == "OPTA_HOLO_A3G3F_SCORED"
    assert out["n_constructs"] == 1
    assert out["n_optA_holo_pass"] == 1
    assert out["winners"] == [cand_id]

    with Path(out["summary_tsv"]).open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 1
    r = rows[0]
    assert r["n_intact_samples"] == "3"
    assert r["n_samples_inspected"] == "4"
    assert r["best_seed"] == "202"
    assert r["best_sample"] == "seed-202_sample-0"
    assert r["n_gals_engaged"] == "3"
    assert r["ch_pi_trp_tyr_gal"] == "3"
    assert r["o4_hbond_ok"] == "True"
    assert r["stalk_packed"] == "True"
    assert r["optA_holo_pass"] == "True"

    with Path(out["per_seed_tsv"]).open("r", encoding="utf-8") as fh:
        seed_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(seed_rows) == 2
    assert [sr["seed"] for sr in seed_rows] == ["101", "202"]
    assert seed_rows[0]["best_sample"] == "seed-101_sample-1"
    assert seed_rows[0]["n_intact_samples"] == "1"
    assert seed_rows[1]["best_sample"] == "seed-202_sample-0"
    assert seed_rows[1]["n_intact_samples"] == "2"


def _write_head_pose_test_cif(
    path: Path,
    *,
    head_rot_deg_b: float = 0.0,
    head_shift_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_bcd: bool = False,
) -> None:
    """Write a synthetic Sushi4 + NAG(E) + 3-head + stalk CIF for W11-67 HEAD_POSE_DRIFT tests."""
    lines = [
        f"data_{path.stem}",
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
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    # Chain A: 4 residues (Sushi 4 anchor)
    for r in range(1, 5):
        x = 50.0 + 3.8 * (r - 1)
        y = 50.0 + 1.5 * math.sin(r)
        z = 50.0 + 0.5 * r
        lines.append(
            f"ATOM {aid} C CA . ALA A 1 {r} ? {x:.3f} {y:.3f} {z:.3f} 1.00 90.00 0 {r} ALA A 1"
        )
        aid += 1
    # Glycan chain E (C1, C2, O4)
    for an, (gx, gy, gz) in (("C1", (52.0, 48.0, 48.0)), ("C2", (53.2, 47.4, 48.5)), ("O4", (51.0, 46.5, 49.0))):
        lines.append(
            f"HETATM {aid} {an[0]} {an} . NAG E 2 1 ? {gx:.3f} {gy:.3f} {gz:.3f} 1.00 90.00 0 1 NAG E 1"
        )
        aid += 1

    # 3 distinct non-collinear 12-res heads on B, C, D + 8-res stalk
    base_head = [
        (8.0 + 3.0 * math.cos(0.7 * i), 4.0 + 3.0 * math.sin(0.7 * i), 1.5 * i)
        for i in range(12)
    ]
    cx0 = sum(p[0] for p in base_head) / len(base_head)
    cy0 = sum(p[1] for p in base_head) / len(base_head)
    cz0 = sum(p[2] for p in base_head) / len(base_head)

    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    if permute_bcd:
        angles = [angles[1], angles[2], angles[0]]

    rot_rad = math.radians(head_rot_deg_b)
    cr, sr = math.cos(rot_rad), math.sin(rot_rad)

    for c_idx, cid in enumerate(("B", "C", "D")):
        ang = angles[c_idx]
        ca, sa = math.cos(ang), math.sin(ang)
        for ri0, (hx, hy, hz) in enumerate(base_head):
            px, py, pz = hx, hy, hz
            if cid == "B" and (head_rot_deg_b != 0.0 or any(abs(v) > 0 for v in head_shift_b)):
                dx, dy, dz = hx - cx0, hy - cy0, hz - cz0
                rx = dx * cr - dy * sr
                ry = dx * sr + dy * cr
                px = cx0 + rx + head_shift_b[0]
                py = cy0 + ry + head_shift_b[1]
                pz = cz0 + dz + head_shift_b[2]
            wx = 50.0 + px * ca - py * sa
            wy = 50.0 + px * sa + py * ca
            wz = 45.0 + pz
            lines.append(
                f"ATOM {aid} C CA . ALA {cid} 3 {ri0 + 1} ? {wx:.3f} {wy:.3f} {wz:.3f} 1.00 90.00 0 {ri0 + 1} ALA {cid} 1"
            )
            aid += 1
        for k in range(8):
            ri0 = 12 + k
            wx = 50.0 + 6.0 * ca
            wy = 50.0 + 6.0 * sa
            wz = 65.0 + 1.5 * k
            lines.append(
                f"ATOM {aid} C CA . ALA {cid} 3 {ri0 + 1} ? {wx:.3f} {wy:.3f} {wz:.3f} 1.00 90.00 0 {ri0 + 1} ALA {cid} 1"
            )
            aid += 1

    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_compute_head_pose_drift_gate(tmp_path: Path) -> None:
    """Verify W11-67 HEAD_POSE_DRIFT allows symmetric chain permutation and flags HEAD_ROTATED on drift/rotation."""
    ref_cif = tmp_path / "ref.cif"
    perm_cif = tmp_path / "perm.cif"
    rot_cif = tmp_path / "rotated.cif"
    shift_cif = tmp_path / "shifted.cif"

    _write_head_pose_test_cif(ref_cif)
    _write_head_pose_test_cif(perm_cif, permute_bcd=True)
    _write_head_pose_test_cif(rot_cif, head_rot_deg_b=32.0)
    _write_head_pose_test_cif(shift_cif, head_shift_b=(4.5, 0.0, 0.0))

    ev_perm = opta_sc.compute_head_pose_drift(
        perm_cif,
        ref_cif,
        glycan_chains=("E",),
        head_res_range_1based=(1, 12),
    )
    assert ev_perm["head_rotated"] is False
    assert ev_perm["flag"] == "OK"
    assert ev_perm["head_pose_rmsd_A"] <= 0.01
    assert ev_perm["head_pose_max_rot_deg"] <= 0.1
    assert ev_perm["best_chain_perm"] == ["D", "B", "C"]

    ev_rot = opta_sc.compute_head_pose_drift(
        rot_cif,
        ref_cif,
        glycan_chains=("E",),
        head_res_range_1based=(1, 12),
    )
    assert ev_rot["head_rotated"] is True
    assert ev_rot["flag"] == "HEAD_ROTATED"
    assert ev_rot["head_pose_max_rot_deg"] == pytest.approx(32.0, abs=0.5)

    ev_shift = opta_sc.compute_head_pose_drift(
        shift_cif,
        ref_cif,
        glycan_chains=("E",),
        head_res_range_1based=(1, 12),
    )
    assert ev_shift["head_rotated"] is True
    assert ev_shift["flag"] == "HEAD_ROTATED"
    assert ev_shift["head_pose_rmsd_A"] > 2.0


def test_compute_head_pose_drift_circular_permutation_spans(tmp_path: Path) -> None:
    """Verify multi-span head_res_ranges_1based handles Strategy 2 circular-permuted heads."""
    ref_cif = tmp_path / "ref_cp.cif"
    _write_head_pose_test_cif(ref_cif)
    # Build a synthetic CP CIF where head residues 6..12 come before 1..5 on B, C, D
    # Use distinct residue names along 1..12 so sequence matching resolves the permuted spans.
    aa12 = ["ALA", "VAL", "LEU", "ILE", "PHE", "TYR", "TRP", "SER", "THR", "ASN", "GLN", "ASP"]
    lines = []
    for ln in ref_cif.read_text(encoding="utf-8").splitlines():
        toks = ln.split()
        if toks and toks[0] == "ATOM" and toks[6] in ("B", "C", "D"):
            rnum = int(toks[8])
            if 1 <= rnum <= 12:
                toks[5] = aa12[rnum - 1]
                toks[17] = aa12[rnum - 1]
            lines.append(" ".join(toks))
        else:
            lines.append(ln)
    ref_named = tmp_path / "ref_named.cif"
    ref_named.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Now reorder each B/C/D head into (6..12) + 2-res linker + (1..5) + stalk(13..20)
    pred_lines = []
    by_chain: dict[str, dict[int, list[str]]] = {"B": {}, "C": {}, "D": {}}
    other_head = []
    for ln in lines:
        toks = ln.split()
        if toks and toks[0] == "ATOM" and toks[6] in ("B", "C", "D"):
            by_chain[toks[6]].setdefault(int(toks[8]), []).append(ln)
        elif toks and toks[0] != "#":
            other_head.append(ln)
    pred_lines.extend(other_head)
    aid = 5000
    for cid in ("B", "C", "D"):
        new_order = list(range(6, 13)) + [1, 1] + list(range(1, 6)) + list(range(13, 21))
        for new_r, src_r in enumerate(new_order, start=1):
            ln = by_chain[cid][src_r][0]
            toks = ln.split()
            toks[1] = str(aid)
            if new_r in (8, 9):
                toks[5] = "GLY"
                toks[17] = "GLY"
            toks[8] = str(new_r)
            toks[16] = str(new_r)
            pred_lines.append(" ".join(toks))
            aid += 1
    pred_lines.append("#")
    pred_cp = tmp_path / "pred_cp.cif"
    pred_cp.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    ev_cp = opta_sc.compute_head_pose_drift(
        pred_cp,
        ref_named,
        glycan_chains=("E",),
        head_res_ranges_1based=((6, 12), (1, 5)),
    )
    assert ev_cp["head_rotated"] is False
    assert ev_cp["head_pose_rmsd_A"] <= 0.01
    assert ev_cp["head_pose_max_rot_deg"] <= 0.1
