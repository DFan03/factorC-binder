"""Unit tests for Wave 10 Option M1-A Dry-Run Pipeline (`scripts/design/n624_wave10_m1_a.py`)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(DESIGN_DIR), str(COLAB_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m1_whole_enzyme_check as m1w  # noqa: E402
import n624_wave10_m1v2_pocket as m1p  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import prep_m2_sushi345_crop as prep_m2  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import structure as hall_struct  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_m1_a.sh"


def _parse_annotated_atom_site(cif_path: Path) -> list[dict[str, str]]:
    lines = cif_path.read_text(encoding="utf-8").splitlines()
    cols: list[str] = []
    rows: list[dict[str, str]] = []
    in_loop = False
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if s == "loop_":
            in_loop = False
            cols = []
            continue
        if s.startswith("_atom_site."):
            in_loop = True
            cols.append(s.split(".", 1)[1].strip())
            continue
        if in_loop and (s.startswith("ATOM ") or s.startswith("HETATM ")):
            vals = prep_m2._split_cif_row(s)
            if len(vals) >= len(cols):
                rows.append(dict(zip(cols, vals)))
        elif in_loop and (s.startswith("#") or s.startswith("_")):
            in_loop = False
    return rows


def test_m1_a_inert_wall_crop_tokens_bonds_and_annotations(tmp_path: Path) -> None:
    """Verify inert-SER Sushi4(549..632) + A:51 ASN + 12-sugar A3G3F + 115-135 NTF2 crop (<=365<=384 tokens)."""
    fb_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    a2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not (fb_cif.exists() and a2_cif.exists()):
        pytest.skip("full_bare_model.cif / arm2_a3g3f_model.cif not staged locally")

    cmap = m1a.build_m1_a_inert_wall_crop(
        fb_cif,
        a2_cif,
        tmp_path / "prep",
        distal_hotspot_chains=("K", "N"),
        stem="m1_a_kn_crop",
    )
    assert cmap["n_wall_residues"] == 84
    assert cmap["n_inert_wall_residues"] == 83
    assert cmap["n624_local_res"] == 51
    assert cmap["n_glycan_heavy_atoms"] == 146
    assert cmap["n_glycan_chains"] == 12
    assert cmap["n_struct_conn_bonds"] == 12
    assert cmap["binder_seg_range"] == [115, 135]
    assert cmap["cath_code"] == "3.10.450.x"
    assert cmap["max_total_tokens_with_binder"] == 365
    assert cmap["max_total_tokens_with_binder"] <= 384

    cif_path = Path(cmap["crop_cif"])
    txt = cif_path.read_text(encoding="utf-8")
    assert "MAN MAN 'D-SACCHARIDE, ALPHA LINKING'" in txt
    assert "FUC FUC 'L-SACCHARIDE, ALPHA LINKING'" in txt
    conns = [ln for ln in txt.splitlines() if ln.startswith("covale covale")]
    assert len(conns) == 12
    assert "A 51 A ND2 ASN 51 1_555 C 1 C C1 NAG" in conns[0]
    assert "K 1 K O4 NAG . 1_555 N 1 N C1 GAL" in conns[-1]

    rows = _parse_annotated_atom_site(cif_path)
    wall = [r for r in rows if r["label_asym_id"] == "A"]
    binder = [r for r in rows if r["label_asym_id"] == "B"]
    gly = [r for r in rows if r["label_asym_id"] in set(prep_m2.FULL_A3G3F_GLYCAN_CHAINS)]
    assert len(gly) == 146
    assert len(binder) == 1
    assert binder[0]["annotation_expsegmin_1_residue"] == "115"
    assert binder[0]["annotation_expsegmax_1_residue"] == "135"
    assert binder[0]["condition_cath-label_1_residue"] == "3.10.450.x"

    # A:51 stays ASN (with ND2); all other 83 wall residues are SER backbone-only in C_CRDGRP=1, C_HOT=False
    a51 = [r for r in wall if int(r["label_seq_id"]) == 51]
    assert a51 and all(r["label_comp_id"] == "ASN" for r in a51)
    assert "ND2" in {r["label_atom_id"] for r in a51}
    assert all(r["condition_hotspot_1_atom"] == "False" for r in a51)

    other_wall = [r for r in wall if int(r["label_seq_id"]) != 51]
    assert len({int(r["label_seq_id"]) for r in other_wall}) == 83
    for r in other_wall:
        assert r["label_comp_id"] == "SER"
        assert r["condition_sequence_1_residue"] == "SER"
        assert r["condition_index_1_residue"] == "True"
        assert r["condition_CoordinateGroup_1_atom"] == "1"
        assert r["condition_hotspot_1_atom"] == "False"
        assert r["label_atom_id"] in {"N", "CA", "C", "O"}

    # Distal hotspots strictly on K,N; zero hotspots on stem/other sugars
    hot_gly_chains = {r["label_asym_id"] for r in gly if r["condition_hotspot_1_atom"] == "True"}
    assert hot_gly_chains == {"K", "N"}
    assert all(r["condition_CoordinateGroup_1_atom"] == "1" for r in gly)
    assert all(r["condition_rasa-binned_1_atom"] == "0" for r in gly)
    # Exact RFD4 v0.0.3 index-group & condition column order: covalently linked A + C..N share idxgrp=0, B=1
    assert all(r["condition_index-group_1_token"] == "0" for r in wall)
    assert all(r["condition_index-group_1_token"] == "0" for r in gly)
    assert binder[0]["condition_index-group_1_token"] == "1"
    hb_on_kn = [r for r in gly if r["label_asym_id"] in {"K", "N"} and r["condition_hbond_1_atom"] == "3"]
    hb_off = [r for r in gly if r["label_asym_id"] not in {"K", "N"} and r["condition_hbond_1_atom"] != "0"]
    pi_on_kn = [r for r in gly if r["label_asym_id"] in {"K", "N"} and r["condition_pistack_1_atom"] == "True"]
    assert len(hb_on_kn) > 0 and len(hb_off) == 0 and len(pi_on_kn) > 0
    atom_site_cols = [ln.strip() for ln in txt.splitlines() if ln.strip().startswith("_atom_site.condition_")]
    assert atom_site_cols == [
        "_atom_site.condition_sequence_1_residue",
        "_atom_site.condition_index_1_residue",
        "_atom_site.condition_hotspot_1_atom",
        "_atom_site.condition_rasa-binned_1_atom",
        "_atom_site.condition_hbond_1_atom",
        "_atom_site.condition_pistack_1_atom",
        "_atom_site.condition_index-group_1_token",
        "_atom_site.condition_cath-label_1_residue",
        "_atom_site.condition_CoordinateGroup_1_atom",
    ]


def test_a3m_lowercase_insertion_safe_7col_masking_and_controls() -> None:
    """Verify A3M 7-column homolog masking preserves lowercase insertions and strips templates."""
    wt = cs.GAL3C_C173S_SEQ
    mut7 = m1a.build_gal3c_7a_sequence(wt)
    assert len(mut7) == len(wt)
    for pos, exp_wt in zip(m1a.GAL3C_7A_POSITIONS_0BASED, m1a.GAL3C_7A_EXPECTED_WT):
        assert wt[pos] == exp_wt
        assert mut7[pos] == "A"

    # Build synthetic A3M with lowercase insertions BEFORE, BETWEEN, and AFTER the 7 masked columns
    hom1 = "abc" + wt[:45] + "zz" + wt[45:65] + "qrst" + wt[65:73] + "m" + wt[73:] + "xy"
    hom2 = wt[:44] + "kk" + wt[44:]
    payload = {
        "name": "wt_gal3c",
        "sequences": [
            {
                "protein": {
                    "id": "B",
                    "sequence": wt,
                    "unpairedMsa": f">query\n{wt}\n>hom1\n{hom1}\n>hom2\n{hom2}\n",
                    "pairedMsa": f">query\n{wt}\n>hom_p\n{hom1}\n",
                    "templates": [{"mmcif": "dummy"}],
                }
            }
        ],
    }
    patched = m1a.mask_gal3c_7a_msa_payload(payload)
    prot = patched["sequences"][0]["protein"]
    assert prot["sequence"] == mut7
    assert prot["templates"] == []

    for msa_key in ("unpairedMsa", "pairedMsa"):
        recs = hall_pred.parse_a3m(prot[msa_key])
        assert recs[0][1] == mut7
        for _, hseq in recs[1:]:
            # Lowercase insertions preserved verbatim
            assert [c for c in hseq if c.islower()] == [c for c in (hom1 if "abc" in hseq else hom2) if c.islower()]
            match_cols = [c for c in hseq if not c.islower()]
            assert len(match_cols) == len(wt)
            for idx in range(len(wt)):
                if idx in m1a.GAL3C_7A_POSITIONS_0BASED:
                    assert match_cols[idx] == "-"
                else:
                    assert match_cols[idx] == wt[idx]

    # Folded pocket-Ala ntf2_04 control preserves 0/0/0 even when pocket site sits at N-X-pos
    seq_with_n = "ADEFGHIKLMNQRTVWYADEFGHIKLM"
    # pos1=13 is 'R' at index 12 (2 after 'N' at index 10 -> mutating to 'S' would create NQS sequon!)
    ctl = m1a.make_ntf2_pocket_ala_control(seq_with_n, [1, 13, 15])
    assert w10.count_seq_hygiene(ctl)["hygiene_000_ok"] == 1
    assert ctl[12] == "A"  # avoided N-Q-S sequon!


def test_m1_a_pre_mpnn_2seed_pass_and_circuit_breaker() -> None:
    assert m1a.evaluate_m1_a_pre_mpnn_gate(
        {"full_bare_clash_3A": 2, "sushi4_clash_3A": 0, "rg_norm": 2.40, "f_bur_gal": 0.68, "globularity_ok": 1}
    ) == 1
    assert m1a.evaluate_m1_a_pre_mpnn_gate(
        {"full_bare_clash_3A": 3, "sushi4_clash_3A": 0, "rg_norm": 2.40, "f_bur_gal": 0.70, "globularity_ok": 1}
    ) == 0
    assert m1a.evaluate_m1_a_pre_mpnn_gate(
        {"full_bare_clash_3A": 0, "sushi4_clash_3A": 1, "rg_norm": 2.40, "f_bur_gal": 0.70, "globularity_ok": 1}
    ) == 0

    good = {
        "design_id": "m1a_kn_001_lmpnn1",
        "is_ctl": 0,
        "binds_glyco_ok": 1,
        "glyco_ipTM": 0.52,
        "ipsae_glycan_min": 0.28,
        "glyco_stereo_ok": 1,
        "m1_n624_gly_c45": 24,
        "m1_n624_hbonds": 8,
        "m1_sushi4_c45": 2,
        "protein_ipTM": 0.14,
        "bare_sushi4_ipTM": 0.15,
        "full_bare_clash_3A": 0,
        "binder_pLDDT": 84.0,
        "apo_pLDDT": 88.0,
        "apo_monomer_ok": 1,
        "rg_norm": 2.25,
        "cys_cnt": 0,
        "pro_cnt": 0,
        "sequon_cnt": 0,
    }
    assert m1a.evaluate_m1_a_pass(good) == 1
    assert m1a.evaluate_m1_a_pass({**good, "ipsae_glycan_min": 0.19}) == 0
    assert m1a.evaluate_m1_a_pass({**good, "glyco_stereo_ok": 0}) == 0
    assert m1a.evaluate_m1_a_pass({**good, "m1_sushi4_c45": 6}) == 0
    assert m1a.evaluate_m1_a_pass({**good, "bare_sushi4_ipTM": 0.30}) == 0

    cb_stop = m1a.evaluate_m1_a_circuit_breaker([{"design_id": "d1", "is_ctl": 0, "glyco_ipTM": 0.30, "glyco_stereo_ok": 0, "m1_a_pass": 0}])
    assert cb_stop["circuit_breaker_stop"] is True
    cb_go = m1a.evaluate_m1_a_circuit_breaker([{"design_id": "d1", "is_ctl": 0, "glyco_ipTM": 0.26, "glyco_stereo_ok": 1, "m1_a_pass": 0}])
    assert cb_go["circuit_breaker_stop"] is False


def test_m1_a_ligand_mpnn_wrapper_signature_and_filtering(tmp_path: Path) -> None:
    pdb_p = tmp_path / "m1a_kn_001.pdb"
    pdb_p.write_text(
        cc.format_pdb_line(1, "CA", "SER", "A", 1, [0.0, 0.0, 0.0], "C") + "\n"
        + "".join(
            cc.format_pdb_line(i + 2, "CA", "LEU", "B", i + 1, [5.0 + i, 0.0, 0.0], "C") + "\n"
            for i in range(10)
        )
        + cc.format_pdb_line(12, "C1", "GAL", "N", 1, [5.0, 3.0, 0.0], "C", record="HETATM") + "\n"
        + "END\n",
        encoding="utf-8",
    )
    lig_ckpt = tmp_path / "ligandmpnn_v_32_010_25.pt"
    sc_ckpt = tmp_path / "ligandmpnn_sc_v_32_002_16.pt"
    lig_ckpt.write_bytes(b"lig")
    sc_ckpt.write_bytes(b"sc")

    seen_cmds: list[list[str]] = []

    def _fake_subproc(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        out_dir = Path(cmd[cmd.index("--out_folder") + 1])
        fa = out_dir / "seqs" / f"{pdb_p.stem}.fa"
        fa.parent.mkdir(parents=True, exist_ok=True)
        fa.write_text(
            ">m1a_kn_001, T=0.1\nS:LLLLLLLLLL\n"
            ">m1a_kn_001, id=1, overall_confidence=0.95\nS:DEKRCGHILM\n"   # Cys -> reject
            ">m1a_kn_001, id=2, overall_confidence=0.92\nS:AAAAAAAADE\n"   # Ala=0.80 -> reject
            ">m1a_kn_001, id=3, overall_confidence=0.89\nS:ADEKRQGHIL\n",  # clean 0/0/0, ala=0.10 -> keep
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    shortlist = [
        {
            "parent_backbone_id": "m1a_kn_001",
            "branch_tag": "kn",
            "binder_len": 10,
            "complex_pdb": str(pdb_p),
            "f_bur_gal": 0.72,
            "full_bare_clash_3A": 0,
            "sushi4_clash_3A": 0,
            "m1_a_pre_mpnn_ok": 1,
        }
    ]
    with patch.object(m1p.subprocess, "run", side_effect=_fake_subproc):
        rows = m1a.run_m1_a_ligand_mpnn_for_shortlist(
            shortlist,
            mpnn_py="/usr/bin/python3",
            mpnn_dir=tmp_path / "mpnn",
            mpnn_out_dir=tmp_path / "mpnn_out",
            lig_ckpt=str(lig_ckpt),
            sc_ckpt=str(sc_ckpt),
            keep_top_per_bb=1,
            max_ala_frac=0.25,
        )

    assert len(seen_cmds) == 2  # T=0.1 and T=0.2
    assert seen_cmds[0][seen_cmds[0].index("--model_type") + 1] == "ligand_mpnn"
    assert seen_cmds[0][seen_cmds[0].index("--checkpoint_ligand_mpnn") + 1] == str(lig_ckpt)
    assert seen_cmds[0][seen_cmds[0].index("--checkpoint_path_sc") + 1] == str(sc_ckpt)
    assert seen_cmds[0][seen_cmds[0].index("--omit_AA") + 1] == "CP"
    assert "--bias_AA_per_residue" in seen_cmds[0]

    assert len(rows) == 1
    assert rows[0]["design_id"] == "m1a_kn_001_lmpnn1"
    assert rows[0]["sequence"] == "ADEKRQGHIL"
    assert rows[0]["ala_frac"] == pytest.approx(0.10)
    assert rows[0]["hygiene_000_ok"] == 1


def test_m1_a_dry_check_argon_audit_and_server_hygiene(tmp_path: Path) -> None:
    assert m1a.main(["--dry-check", "--run", str(tmp_path / "run")]) == 0

    cand_seq = str(rec.B_SEEDS[0]["sequence"])
    ctl_ntf2 = m1a.make_ntf2_pocket_ala_control(cand_seq, m1a.DEFAULT_NTF2_04_POCKET_1BASED)

    def _mk(did: str, bb: str, seq: str, *, is_ctl: int, g_ip: float, b_ip: float, b_ok: int, apo: float) -> dict:
        hyg = w10.count_seq_hygiene(seq)
        row = {
            **w10.make_lineage_fields(
                module_role="M1_A_DRYRUN", parent_backbone_id=bb, sequence_track="test",
                parent_wt_id=bb, oracle_seed="1,2", seq=seq,
            ),
            "design_id": did,
            "is_ctl": is_ctl,
            **hyg,
            "glyco_ipTM": g_ip,
            "ipsae_glycan_min": 0.35 if b_ok else 0.02,
            "glyco_stereo_ok": 1,
            "protein_ipTM": 0.12,
            "bare_sushi4_ipTM": b_ip,
            "m1_n624_gly_c45": 28 if b_ok else 2,
            "m1_n624_hbonds": 8 if b_ok else 0,
            "m1_sushi4_c45": 1,
            "full_bare_clash_3A": 0,
            "binder_pLDDT": 86.0,
            "apo_pLDDT": apo,
            "apo_monomer_ok": 1,
            "rg_norm": 2.20,
            "binds_glyco_ok": b_ok,
        }
        row["m1_a_pass"] = m1a.evaluate_m1_a_pass(row)
        return row

    rows = [
        _mk("m1a_kn_001_lmpnn1", "m1a_kn_001", cand_seq, is_ctl=0, g_ip=0.55, b_ip=0.12, b_ok=1, apo=89.0),
        _mk("WT_LECTIN-Gal3C-C173S", "WT_Gal3C_C173S", cs.GAL3C_C173S_SEQ, is_ctl=0, g_ip=0.85, b_ip=0.12, b_ok=1, apo=95.0),
        _mk("WT_LECTIN-Gal3C-C173S-7A_ctl", "WT_Gal3C_C173S", m1a.GAL3C_C173S_7A_SEQ, is_ctl=1, g_ip=0.14, b_ip=0.11, b_ok=0, apo=88.0),
        _mk("ntf2_04_pocket_ala_ctl", "ntf2_04", ctl_ntf2, is_ctl=1, g_ip=0.11, b_ip=0.10, b_ok=0, apo=90.0),
    ]
    prom_tsv = tmp_path / "m1_a_promoted.tsv"
    denovo_tsv = tmp_path / "m1_a_denovo_only.tsv"
    w10.write_lineage_tsv(prom_tsv, rows)
    w10.write_lineage_tsv(denovo_tsv, [r for r in rows if not r["design_id"].startswith("WT_LECTIN")])

    p_aud = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(prom_tsv), "--profile", "whole_enzyme_check", "--min-pass-count", "1",
            "--check-sequences", str(denovo_tsv), "--name-col", "design_id", "--forbid-sequon",
        ],
        capture_output=True, text=True,
    )
    assert p_aud.returncode == 0, f"argon_audit failed:\n{p_aud.stdout}\n{p_aud.stderr}"

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    p_priv = subprocess.run(
        [sys.executable, str(ARGON_AUDIT), "--check-privacy", str(DESIGN_DIR / "n624_wave10_m1_a.py"), str(SERVER_SH)],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"


# ---------------- Synthetic Fixture Builders for End-to-End Unit Tests ----------------
def _nerf_place(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond_len: float, angle_deg: float, torsion_deg: float) -> np.ndarray:
    """Place atom D given A, B, C using standard NeRF internal coordinates (A, deg)."""
    bc = c - b
    bc_u = bc / np.linalg.norm(bc)
    n = np.cross(b - a, bc_u)
    n_norm = np.linalg.norm(n)
    n_u = (n / n_norm) if n_norm > 1e-8 else np.array([0.0, 0.0, 1.0])
    m = np.cross(n_u, bc_u)
    th = math.radians(180.0 - angle_deg)
    ph = math.radians(torsion_deg)
    d2 = np.array([
        bond_len * math.cos(th),
        bond_len * math.sin(th) * math.cos(ph),
        bond_len * math.sin(th) * math.sin(ph),
    ])
    return c + d2[0] * bc_u + d2[1] * m + d2[2] * n_u


def _build_globular_two_helix_binder(
    anchor_pt: np.ndarray,
    *,
    n_res: int = 20,
    extra_pocket_points: list[np.ndarray] | None = None,
) -> list[dict]:
    """Generate a compact 2-helix hairpin Chain B (`globularity_ok == 1`, `max_single_helix_frac <= 0.55`)."""
    # 8-res alpha-helix + 4-res compact hairpin turn + 8-res alpha-helix (rg_norm ~ 2.54 <= 2.70, max_helix = 0.40)
    turn_pp = ((60.0, 40.0), (90.0, 10.0), (-80.0, 130.0), (60.0, 30.0))
    n1 = max(6, (n_res - len(turn_pp)) // 2)
    n2 = max(6, n_res - len(turn_pp) - n1)
    phi_psi: list[tuple[float, float]] = [(-60.0, -45.0)] * n1 + list(turn_pp) + [(-60.0, -45.0)] * n2
    n_res = len(phi_psi)

    coords_n: list[np.ndarray] = [np.array([0.0, 0.0, 0.0])]
    coords_ca: list[np.ndarray] = [np.array([1.458, 0.0, 0.0])]
    coords_c: list[np.ndarray] = [
        _nerf_place(np.array([-1.0, 1.0, 0.0]), coords_n[0], coords_ca[0], 1.525, 111.2, 180.0)
    ]
    coords_o: list[np.ndarray] = [
        _nerf_place(coords_n[0], coords_ca[0], coords_c[0], 1.231, 120.8, 180.0)
    ]

    for i in range(1, n_res):
        _, prev_psi = phi_psi[i - 1]
        cur_phi, _ = phi_psi[i]
        n_i = _nerf_place(coords_n[i - 1], coords_ca[i - 1], coords_c[i - 1], 1.329, 116.2, prev_psi)
        ca_i = _nerf_place(coords_ca[i - 1], coords_c[i - 1], n_i, 1.458, 121.7, 180.0)
        c_i = _nerf_place(coords_c[i - 1], n_i, ca_i, 1.525, 111.2, cur_phi)
        o_i = _nerf_place(n_i, ca_i, c_i, 1.231, 120.8, 180.0)
        coords_n.append(n_i)
        coords_ca.append(ca_i)
        coords_c.append(c_i)
        coords_o.append(o_i)

    # Translate so centroid sits at anchor_pt
    all_ca = np.asarray(coords_ca, dtype=np.float64)
    shift = np.asarray(anchor_pt, dtype=np.float64) - all_ca.mean(axis=0)
    atoms: list[dict] = []
    for i in range(n_res):
        rnum = i + 1
        for an, el, xyz in (
            ("N", "N", coords_n[i] + shift),
            ("CA", "C", coords_ca[i] + shift),
            ("C", "C", coords_c[i] + shift),
            ("O", "O", coords_o[i] + shift),
        ):
            atoms.append({"group": "ATOM", "chain": "B", "resnum": rnum, "comp": "SER", "atom": an, "el": el, "xyz": xyz})
    if extra_pocket_points:
        # Add polar sidechain atoms (OG) on residues 1..len(extra_pocket_points) wrapping distal sugar
        for idx, pt in enumerate(extra_pocket_points[:n_res], start=1):
            atoms.append(
                {
                    "group": "ATOM",
                    "chain": "B",
                    "resnum": idx,
                    "comp": "SER",
                    "atom": "OG",
                    "el": "O",
                    "xyz": np.asarray(pt, dtype=np.float64),
                }
            )
    return atoms


def _write_simple_mmcif(path: Path, atoms: list[dict], *, block_name: str = "syn") -> Path:
    lines = [
        f"data_{block_name}",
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
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    chains_seen: dict[str, int] = {}
    for serial, a in enumerate(atoms, start=1):
        ch = str(a["chain"])
        ent = chains_seen.setdefault(ch, len(chains_seen) + 1)
        grp = str(a.get("group") or ("HETATM" if ch not in ("A", "B") else "ATOM"))
        rnum = int(a["resnum"])
        lbl_seq = str(rnum) if grp == "ATOM" else "."
        xyz = np.asarray(a["xyz"], dtype=np.float64)
        lines.append(
            f"{grp} {serial} {a['el']} {a['atom']} . {a['comp']} {ch} {ent} {lbl_seq} ? "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 88.00 {rnum} {a['comp']} {ch} {a['atom']} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _idealize_fixture_glycan_bonds(
    prot_atoms: list[dict],
    gly_atoms: list[dict],
    *,
    anchor_res: int,
) -> tuple[list[dict], list[dict]]:
    """Regularize glycosidic bond lengths to 1.44 A and ASN CG-ND2-C1 to 120 deg for stereochem fixtures."""
    p_out = [dict(a, xyz=np.asarray(a["xyz"], dtype=np.float64).copy()) for a in prot_atoms]
    g_out = [dict(a, xyz=np.asarray(a["xyz"], dtype=np.float64).copy()) for a in gly_atoms]
    children: dict[str, list[str]] = {}
    for c1, _, _, _, c2, _, _ in prep_m2.A3G3F_COVALENT_BONDS:
        if c1 != "A":
            children.setdefault(c1, []).append(c2)

    def _subtree(root: str) -> set[str]:
        seen = {root}
        stack = [root]
        while stack:
            cur = stack.pop()
            for nxt in children.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    # Adjust each sugar-sugar bond length to 1.44 A and ensure expected C1 anomer sign in tree order
    for c1, _, a1, _, c2, a2, _ in prep_m2.A3G3F_COVALENT_BONDS:
        if c1 == "A":
            continue
        p1 = next(a["xyz"] for a in g_out if str(a["chain"]) == c1 and str(a["atom"]) == a1)
        c2_atoms = [a for a in g_out if str(a["chain"]) == c2]
        c2_map = {str(a["atom"]): a["xyz"] for a in c2_atoms}
        p2 = c2_map[a2]
        ccd2 = str(c2_atoms[0]["comp"]).upper()
        _, exp_sign = hall_struct.EXPECTED_SUGAR_STEREO.get(ccd2, ("4C1", +1))
        n_anom = np.cross(c2_map["O5"] - p2, c2_map["C2"] - p2)
        n_norm = float(np.linalg.norm(n_anom))
        v = p2 - p1
        d = float(np.linalg.norm(v))
        cur_score = float(np.dot(n_anom, p1 - p2)) / max(n_norm * max(d, 1e-6), 1e-6)
        if exp_sign * cur_score < 0.25 and n_norm > 1e-6:
            # Translate subtree so (p1 - p2_new) aligns with exp_sign * n_anom at 1.44 A
            desired_p2 = p1 - float(exp_sign) * 1.44 * (n_anom / n_norm)
            shift = desired_p2 - p2
            sub = _subtree(c2)
            for a in g_out:
                if str(a["chain"]) in sub:
                    a["xyz"] = a["xyz"] + shift
        elif d > 1e-6 and not (1.38 <= d <= 1.50):
            shift = (1.44 - d) * (v / d)
            sub = _subtree(c2)
            for a in g_out:
                if str(a["chain"]) in sub:
                    a["xyz"] = a["xyz"] + shift

    # Set anchor ASN ND2 & CG at ideal 1.45 A / 120 deg relative to root NAG C:1 C1
    c1_pt = next(a["xyz"] for a in g_out if str(a["chain"]) == "C" and str(a["atom"]) == "C1")
    nd2_atom = next(a for a in p_out if str(a["chain"]) == "A" and int(a["resnum"]) == anchor_res and str(a["atom"]) == "ND2")
    cg_atom = next(a for a in p_out if str(a["chain"]) == "A" and int(a["resnum"]) == anchor_res and str(a["atom"]) == "CG")
    u = nd2_atom["xyz"] - c1_pt
    u = u / max(float(np.linalg.norm(u)), 1e-6)
    nd2_new = c1_pt + 1.45 * u
    perp = np.cross(u, np.array([0.0, 0.0, 1.0]))
    if float(np.linalg.norm(perp)) < 1e-4:
        perp = np.cross(u, np.array([1.0, 0.0, 0.0]))
    perp /= float(np.linalg.norm(perp))
    cg_new = nd2_new + 1.33 * (math.cos(math.radians(120.0)) * (-u) + math.sin(math.radians(120.0)) * perp)
    nd2_atom["xyz"] = nd2_new
    cg_atom["xyz"] = cg_new
    return p_out, g_out


def _load_or_build_fixture_target(tmp_path: Path) -> tuple[Path, list[dict], list[dict], list[dict]]:
    """Return `(full_bare_cif_path, full_bare_atoms, sushi4_local_atoms, grafted_12_sugars)`."""
    fb_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    a2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not (fb_cif.exists() and a2_cif.exists()):
        pytest.skip("full_bare_model.cif / arm2_a3g3f_model.cif not staged locally")
    fb_atoms_raw = cc.parse_struct_heavy_atoms(fb_cif)
    a2_atoms = prep_m2.parse_cif_atoms(a2_cif)
    gly_atoms_raw = prep_m2.graft_core_glycan_onto_full_bare(
        prep_m2.parse_cif_atoms(fb_cif), a2_atoms, chains=prep_m2.FULL_A3G3F_GLYCAN_CHAINS
    )
    fb_atoms, gly_atoms = _idealize_fixture_glycan_bonds(
        fb_atoms_raw, gly_atoms_raw, anchor_res=m1w.FULL_BARE_N624_RES
    )
    # Build local Sushi4(549..632) renumbered 1..84 (preserving exact idealized ASN51 ND2/CG)
    s4_local = []
    for a in fb_atoms:
        if str(a["chain"]) == "A" and m1w.SUSHI4_CROP_START <= int(a["resnum"]) <= m1w.SUSHI4_CROP_END:
            ac = dict(a)
            ac["resnum"] = int(a["resnum"]) - m1w.SUSHI4_CROP_START + 1
            s4_local.append(ac)
    return fb_cif, fb_atoms, s4_local, gly_atoms


def _build_pocket_wrapping_points(gal_atoms: list[dict], avoid_xyz: np.ndarray, n_pts: int = 16) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute a binder centroid and 3.1 A polar pocket points around distal Gal `N` clear of Chain A."""
    gal_xyz = np.asarray([a["xyz"] for a in gal_atoms], dtype=np.float64)
    gal_cent = gal_xyz.mean(axis=0)
    # Direction pointing strictly away from nearest protein atom
    d_prot = np.linalg.norm(avoid_xyz - gal_cent[None, :], axis=1)
    away = gal_cent - avoid_xyz[int(np.argmin(d_prot))]
    away /= max(float(np.linalg.norm(away)), 1e-6)
    binder_cent = gal_cent + 12.0 * away

    # Surround Gal atoms on a ~3.0 A shell biased away from protein (zero clashes, high SASA burial + H-bonds)
    sphere = cc._fibonacci_sphere(32)
    pts: list[np.ndarray] = []
    for vec in sphere:
        pt = gal_cent + 3.2 * vec
        if float(np.linalg.norm(avoid_xyz - pt[None, :], axis=1).min()) > 5.0:
            if float(np.linalg.norm(gal_xyz - pt[None, :], axis=1).min()) >= 2.2:
                pts.append(pt)
        if len(pts) >= n_pts:
            break
    # Ensure direct <= 3.3 A polar contacts with Gal/NAG N/O atoms for H-bonds
    for a in gal_atoms:
        if str(a["el"]).upper() in ("N", "O") and len(pts) < n_pts + 6:
            cand = np.asarray(a["xyz"], dtype=np.float64) + 2.9 * away
            if float(np.linalg.norm(avoid_xyz - cand[None, :], axis=1).min()) > 5.0:
                pts.append(cand)
    return binder_cent, pts


def _write_fake_af3_bundle(
    out_dir: Path,
    jname: str,
    atoms: list[dict],
    *,
    glyco_iptm: float,
    prot_iptm: float,
    plddt: float = 0.88,
    pae_gly: float = 2.0,
    bare: bool = False,
    apo: bool = False,
) -> tuple[Path, dict, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cif_p = _write_simple_mmcif(out_dir / f"{jname}_model.cif", atoms, block_name=jname)

    if apo:
        b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
        summary = {"iptm": 0.0, "ptm": 0.90, "chain_iptm": [0.0], "chain_pair_iptm": [[0.90]]}
        conf = {
            "atom_chain_ids": ["B"] * len(b_atoms),
            "atom_plddts": [100.0 * plddt] * len(b_atoms),
            "token_chain_ids": ["B"] * len({int(a["resnum"]) for a in b_atoms}),
            "pae": [[1.0]],
        }
    else:
        cx = hall_struct.load_structure(cif_p, target_chain="A", binder_chain="B")
        tok_ids: list[str] = []
        for cid in ("A", "B"):
            if cid in cx.all_chains:
                tok_ids.extend([cid] * cx.all_chains[cid].n_res)
        gly_cids = list(cx.glycan_chains.keys())
        for cid in gly_cids:
            tok_ids.extend([cid] * len(cx.glycan_chains[cid].xyz))
        n_tok = len(tok_ids)
        pae = np.full((n_tok, n_tok), 22.0, dtype=np.float64)
        np.fill_diagonal(pae, 1.0)
        b_idx = [i for i, c in enumerate(tok_ids) if c == "B"]
        g_idx = [i for i, c in enumerate(tok_ids) if c in set(gly_cids)]
        if g_idx:
            for bi in b_idx:
                for gi in g_idx:
                    pae[bi, gi] = float(pae_gly)
                    pae[gi, bi] = float(pae_gly)

        n_ch = 2 + len(gly_cids)
        pair_mat = [[0.0 for _ in range(n_ch)] for _ in range(n_ch)]
        pair_mat[1][0] = float(prot_iptm)
        pair_mat[0][1] = float(prot_iptm)
        for j in range(2, n_ch):
            pair_mat[1][j] = float(glyco_iptm)
            pair_mat[j][1] = float(glyco_iptm)
        summary = {
            "iptm": float(prot_iptm if bare else max(glyco_iptm, prot_iptm)),
            "ptm": 0.85,
            "chain_iptm": [float(prot_iptm), float(prot_iptm if bare else max(glyco_iptm, prot_iptm))]
            + [float(glyco_iptm)] * len(gly_cids),
            "chain_pair_iptm": pair_mat,
        }
        atom_chains = [str(a["chain"]) for a in atoms]
        conf = {
            "atom_chain_ids": atom_chains,
            "atom_plddts": [100.0 * plddt] * len(atom_chains),
            "token_chain_ids": tok_ids,
            "pae": pae.tolist(),
        }

    (out_dir / f"{jname}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
    (out_dir / f"{jname}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
    return cif_p, summary, conf


def _write_synthetic_msa_jsons(tmp_path: Path) -> tuple[Path, Path]:
    """Write minimal valid `full_bare_data.json` (994 aa, res599..601='NGT') and `wt_gal3c_data.json`."""
    fb_seq = "A" * 598 + "NGT" + "A" * (994 - 601)
    assert len(fb_seq) == m1w.FULL_BARE_LEN
    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps(
            {
                "name": "full_bare",
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": fb_seq,
                            "unpairedMsa": f">query\n{fb_seq}\n>hom1\n{fb_seq}\n",
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    wt_gal = cs.GAL3C_C173S_SEQ
    gal_json = tmp_path / "wt_gal3c_c173s_data.json"
    gal_json.write_text(
        json.dumps(
            {
                "name": "wt_gal3c",
                "sequences": [
                    {
                        "protein": {
                            "id": "B",
                            "sequence": wt_gal,
                            "unpairedMsa": (
                                f">query\n{wt_gal}\n"
                                + "".join(f">hom{k}\n{wt_gal}\n" for k in range(1, 7))
                            ),
                            "pairedMsa": f">query\n{wt_gal}\n>hom1\n{wt_gal}\n",
                            "templates": [{"mmcif": "dummy_template"}],
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return fb_json, gal_json


def test_compute_m1_a_bb_metrics_sasa_and_clashes(tmp_path: Path) -> None:
    """Exercise real `_compute_m1_a_bb_metrics` (cc.shrake_rupley_atom_sasa, Kabsch clash, globularity)."""
    _, fb_atoms, s4_local, gly_atoms = _load_or_build_fixture_target(tmp_path)
    fb_xyz = np.asarray([a["xyz"] for a in fb_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    gal_n = [a for a in gly_atoms if str(a["chain"]) == "N"]

    # Case 1: Globular binder wrapping Gal N away from Factor C -> high f_bur_gal, 0 clashes, globular
    b_cent, pok_pts = _build_pocket_wrapping_points(gal_n, fb_xyz, n_pts=20)
    b_near = _build_globular_two_helix_binder(b_cent, n_res=20, extra_pocket_points=pok_pts)
    near_cif = _write_simple_mmcif(tmp_path / "bb_near.cif", s4_local + b_near + gly_atoms, block_name="bb_near")
    met_near = m1a._compute_m1_a_bb_metrics(near_cif, fb_atoms, gal_chains=("N",))
    assert met_near["globularity_ok"] == 1
    assert met_near["rg_norm"] <= 2.70
    assert met_near["max_single_helix_frac"] <= 0.55
    assert met_near["sushi4_clash_3A"] == 0
    assert met_near["full_bare_clash_3A"] == 0
    assert met_near["f_bur_gal"] > 0.30
    assert met_near["gal_c45"] > 0

    # Case 2: Far-away binder -> 0 burial, 0 clashes, pre-MPNN gate fails
    b_far = _build_globular_two_helix_binder(b_cent + np.array([60.0, 60.0, 60.0]), n_res=20)
    far_cif = _write_simple_mmcif(tmp_path / "bb_far.cif", s4_local + b_far + gly_atoms, block_name="bb_far")
    met_far = m1a._compute_m1_a_bb_metrics(far_cif, fb_atoms, gal_chains=("N",))
    assert met_far["f_bur_gal"] == 0.0
    assert met_far["gal_c45"] == 0
    assert met_far["m1_a_pre_mpnn_ok"] == 0


def test_score_m1_a_single_glyco_seed_and_full994(tmp_path: Path) -> None:
    """Exercise real `_score_m1_a_single_glyco_seed` and `score_m1_a_cofold` (`sushi4_a3g3f` + `full994_a3g3f`)."""
    _, fb_atoms, s4_local, gly_atoms = _load_or_build_fixture_target(tmp_path)
    fb_xyz = np.asarray([a["xyz"] for a in fb_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    gal_n = [a for a in gly_atoms if str(a["chain"]) == "N"]
    b_cent, pok_pts = _build_pocket_wrapping_points(gal_n, fb_xyz, n_pts=20)
    binder = _build_globular_two_helix_binder(b_cent, n_res=20, extra_pocket_points=pok_pts)

    class _FakeRunner:
        def predict_json(self, payload, out_dir: Path, job_name: str):
            return _write_fake_af3_bundle(
                out_dir, job_name, s4_local + binder + gly_atoms, glyco_iptm=0.62, prot_iptm=0.11, plddt=0.89, pae_gly=2.0
            )

    s4_seq = "A" * 50 + "NGT" + "A" * 31
    res = m1a._score_m1_a_single_glyco_seed(
        design_id="m1a_kn_001_lmpnn1",
        seq="S" * 20,
        seed=1,
        s4_crop_seq=s4_seq,
        s4_msa=(f">A\n{s4_seq}\n", "", []),
        binder_msa_fields=None,
        full_bare_atoms=fb_atoms,
        runner=_FakeRunner(),
        af3_root=tmp_path / "af3",
    )
    for req_key in (
        "glyco_ipTM", "protein_ipTM", "ipsae_glycan_min", "glyco_stereo_ok",
        "m1_n624_gly_c45", "m1_n624_hbonds", "m1_sushi4_c45", "full_bare_clash_3A",
        "binder_pLDDT", "rg_norm", "max_single_helix_frac", "globularity_ok", "binds_glyco_ok",
    ):
        assert req_key in res, f"Missing key {req_key}"
    assert res["glyco_ipTM"] == pytest.approx(0.62)
    assert res["protein_ipTM"] == pytest.approx(0.11)
    assert res["ipsae_glycan_min"] > 0.20
    assert res["glyco_stereo_ok"] == 1
    assert res["m1_n624_gly_c45"] >= 15
    assert res["m1_n624_hbonds"] >= 6
    assert res["m1_sushi4_c45"] == 0
    assert res["full_bare_clash_3A"] == 0
    assert res["binder_pLDDT"] == pytest.approx(89.0)
    assert res["globularity_ok"] == 1
    assert res["max_single_helix_frac"] <= 0.55
    assert res["binds_glyco_ok"] == 1

    # Also exercise full994_a3g3f context end-to-end
    cp_f, sm_f, cf_f = _write_fake_af3_bundle(
        tmp_path / "full994_raw",
        "m1a_kn_001_full994",
        fb_atoms + binder + gly_atoms,
        glyco_iptm=0.58,
        prot_iptm=0.09,
        plddt=0.87,
        pae_gly=2.2,
    )
    res_f = m1a.score_m1_a_cofold(
        design_id="m1a_kn_001_full994",
        context="full994_a3g3f",
        raw_cif=cp_f,
        summary=sm_f,
        confidences=cf_f,
        full_bare_atoms=fb_atoms,
        out_norm_cif=tmp_path / "full994_norm.cif",
    )
    assert res_f["glyco_ipTM"] == pytest.approx(0.58)
    assert res_f["glyco_stereo_ok"] == 1
    assert res_f["full_bare_clash_3A"] == 0
    assert res_f["binds_glyco_ok"] == 1
    assert res_f["globularity_ok"] == 1


def test_cmd_stage_m1a_ctrl_smoke_pass_and_fail(tmp_path: Path) -> None:
    """Exercise real `cmd_stage_m1a_ctrl_smoke` (both pass & fail-fast) with mocked `AF3HotRunner`."""
    fb_cif, fb_atoms, s4_local, gly_atoms = _load_or_build_fixture_target(tmp_path)
    fb_json, gal_json = _write_synthetic_msa_jsons(tmp_path)
    fb_xyz = np.asarray([a["xyz"] for a in fb_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    gal_n = [a for a in gly_atoms if str(a["chain"]) == "N"]
    b_cent, pok_pts = _build_pocket_wrapping_points(gal_n, fb_xyz, n_pts=20)
    binder_far = _build_globular_two_helix_binder(b_cent + np.array([50.0, 50.0, 50.0]), n_res=20)
    binder_near = _build_globular_two_helix_binder(b_cent, n_res=20, extra_pocket_points=pok_pts)

    def _make_runner_cls(gly_ip: float, b_atoms: list[dict]):
        class _SmokeRunner:
            def __init__(self, **kwargs):
                pass

            def predict_json(self, payload, out_dir: Path, job_name: str):
                if "_apo_" in job_name:
                    return _write_fake_af3_bundle(out_dir, job_name, b_atoms, glyco_iptm=0.0, prot_iptm=0.0, plddt=0.88, apo=True)
                if "_bare_" in job_name:
                    return _write_fake_af3_bundle(out_dir, job_name, s4_local + b_atoms, glyco_iptm=0.0, prot_iptm=0.10, plddt=0.88, bare=True)
                return _write_fake_af3_bundle(out_dir, job_name, s4_local + b_atoms + gly_atoms, glyco_iptm=gly_ip, prot_iptm=0.10, plddt=0.88, pae_gly=20.0 if gly_ip < 0.35 else 2.0)

        return _SmokeRunner

    base_args = SimpleNamespace(
        run=str(tmp_path / "run_ok"),
        full_bare_cif=str(fb_cif),
        full_bare_json=str(fb_json),
        gal3c_msa_json=str(gal_json),
        jax_cache_dir=str(tmp_path / "jax_cache"),
    )
    with patch.object(hall_pred, "AF3HotRunner", _make_runner_cls(0.12, binder_far)):
        assert m1a.cmd_stage_m1a_ctrl_smoke(base_args) == 0
    smoke_json = json.loads((tmp_path / "run_ok" / "ctrl_smoke" / "gal3c_7a_smoke.json").read_text(encoding="utf-8"))
    assert smoke_json["smoke_ok"] is True
    assert smoke_json["apo_pLDDT"] >= 75.0
    assert smoke_json["glyco_ipTM"] < 0.35
    assert smoke_json["binds_glyco_ok"] == 0

    fail_args = SimpleNamespace(**{**vars(base_args), "run": str(tmp_path / "run_fail")})
    with patch.object(hall_pred, "AF3HotRunner", _make_runner_cls(0.68, binder_near)):
        with pytest.raises(RuntimeError, match="7A negative control smoke calibration FAILED"):
            m1a.cmd_stage_m1a_ctrl_smoke(fail_args)


def test_cmd_stage_m1a_af3_2seed_full994_single_runner_and_globularity(tmp_path: Path) -> None:
    """Exercise real `cmd_stage_m1a_af3`: single live AF3HotRunner, full994 scoring, globularity cols, Argon audit."""
    fb_cif, fb_atoms, s4_local, gly_atoms = _load_or_build_fixture_target(tmp_path)
    fb_json, gal_json = _write_synthetic_msa_jsons(tmp_path)
    fb_xyz = np.asarray([a["xyz"] for a in fb_atoms if str(a["chain"]) == "A"], dtype=np.float64)
    gal_n = [a for a in gly_atoms if str(a["chain"]) == "N"]
    b_cent, pok_pts = _build_pocket_wrapping_points(gal_n, fb_xyz, n_pts=20)
    binder_bind = _build_globular_two_helix_binder(b_cent, n_res=20, extra_pocket_points=pok_pts)
    binder_nonbind = _build_globular_two_helix_binder(b_cent + np.array([50.0, 50.0, 50.0]), n_res=20)

    run_dir = tmp_path / "run_af3"
    cand_seq = str(rec.B_SEEDS[0]["sequence"])
    w10.write_lineage_tsv(
        run_dir / "gen" / "m1_a_mpnn.tsv",
        [
            {
                **w10.make_lineage_fields(
                    module_role="M1_A_MPNN",
                    parent_backbone_id="m1a_kn_001",
                    sequence_track="ligandmpnn_kn",
                    parent_wt_id="m1a_kn_001",
                    oracle_seed=4101,
                    seq=cand_seq,
                ),
                "design_id": "m1a_kn_001_lmpnn1",
                "branch_tag": "kn",
                **w10.count_seq_hygiene(cand_seq),
            }
        ],
    )

    tracker = {"live": 0, "peak": 0, "buckets_seen": [], "cleared": 0}

    class _FakeJax:
        def clear_caches(self):
            tracker["cleared"] += 1

    class _TrackingAF3Runner:
        def __init__(self, **kwargs):
            tracker["live"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["live"])
            tracker["buckets_seen"].append(tuple(kwargs.get("buckets", ())))
            self._jax = _FakeJax()
            self._model_params = object()
            self._jitted_apply = object()
            self._device = object()

        def __del__(self):
            tracker["live"] = max(0, tracker["live"] - 1)

        def predict_json(self, payload, out_dir: Path, job_name: str):
            assert self._model_params is not None, "predict_json called on released runner!"
            is_neg_ctl = "7a_ctl" in job_name or "pocket_ala_ctl" in job_name
            is_pos_ctl = job_name.startswith("wt_lectin-gal3c-c173s_") and not is_neg_ctl
            b_atoms = binder_nonbind if is_neg_ctl else binder_bind
            if "_apo_" in job_name:
                return _write_fake_af3_bundle(out_dir, job_name, b_atoms, glyco_iptm=0.0, prot_iptm=0.0, plddt=0.90, apo=True)
            if "_bare_" in job_name:
                return _write_fake_af3_bundle(out_dir, job_name, s4_local + b_atoms, glyco_iptm=0.0, prot_iptm=0.11, plddt=0.88, bare=True)
            if "_full994_" in job_name:
                return _write_fake_af3_bundle(out_dir, job_name, fb_atoms + b_atoms + gly_atoms, glyco_iptm=0.57, prot_iptm=0.09, plddt=0.88, pae_gly=2.0)
            g_ip = 0.12 if is_neg_ctl else (0.86 if is_pos_ctl else 0.61)
            pae_g = 22.0 if is_neg_ctl else 2.0
            return _write_fake_af3_bundle(
                out_dir, job_name, s4_local + b_atoms + gly_atoms, glyco_iptm=g_ip, prot_iptm=0.11, plddt=0.88, pae_gly=pae_g
            )

    orig_release = m1a._release_af3_runner

    def _counting_release(r):
        if getattr(r, "_model_params", None) is not None:
            tracker["live"] = max(0, tracker["live"] - 1)
        orig_release(r)

    args = SimpleNamespace(
        run=str(run_dir),
        full_bare_cif=str(fb_cif),
        full_bare_json=str(fb_json),
        gal3c_msa_json=str(gal_json),
        pilot_dir=str(tmp_path / "no_pilot"),
        jax_cache_dir=str(tmp_path / "jax_cache"),
        max_bbs=6,
    )
    with patch.object(hall_pred, "AF3HotRunner", _TrackingAF3Runner), patch.object(
        m1a, "_release_af3_runner", side_effect=_counting_release
    ):
        assert m1a.cmd_stage_m1a_af3(args) == 0

    # BLOCKER 4: never >1 live AF3HotRunner simultaneously; both bucket sets used sequentially
    assert tracker["peak"] == 1
    assert tracker["buckets_seen"] == [(256, 384, 512), (1280, 1536)]
    assert tracker["cleared"] >= 2

    summ = gb.read_tsv(run_dir / "m1_a_summary.tsv")
    prom = gb.read_tsv(run_dir / "m1_a_promoted.tsv")
    assert len(summ) == 4  # 1 de novo + 3 controls
    assert len(prom) == 4
    # DEFECT 6: max_single_helix_frac & globularity_ok preserved in both TSVs
    for tbl in (summ, prom):
        for r in tbl:
            assert r.get("max_single_helix_frac") not in (None, "")
            assert r.get("globularity_ok") == "1"
    dn_row = next(r for r in summ if r["design_id"] == "m1a_kn_001_lmpnn1")
    assert dn_row["m1_a_pass"] == "1"
    assert float(dn_row["full994_glyco_ipTM"]) == pytest.approx(0.57)
    assert dn_row["full994_binds_glyco_ok"] == "1"

    p_aud = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(run_dir / "m1_a_summary.tsv"), "--profile", "whole_enzyme_check", "--min-pass-count", "1",
            "--check-sequences", str(run_dir / "m1_a_denovo_only.tsv"), "--name-col", "design_id", "--forbid-sequon",
        ],
        capture_output=True, text=True,
    )
    assert p_aud.returncode == 0, f"argon_audit failed:\n{p_aud.stdout}\n{p_aud.stderr}"


def test_rfd4_oom_retry_run_name_and_zero_gate_rows_raises(tmp_path: Path) -> None:
    """Verify DEFECT 5: `_bs{bs}` suffix in `run_name_` on OOM retry & RuntimeError on 0 generated CIFs."""
    spec_yaml = tmp_path / "spec.yaml"
    spec_yaml.write_text("dummy: {}\n", encoding="utf-8")
    seen_run_names: list[str] = []

    def _fake_rfd4_oom_then_ok(cmd, **kwargs):
        rn = next(tok.split("=", 1)[1] for tok in cmd if tok.startswith("run_name_="))
        out_d = Path(next(tok.split("=", 1)[1] for tok in cmd if tok.startswith("out_dir=")))
        seen_run_names.append(rn)
        if rn.endswith("_bs2"):
            return SimpleNamespace(returncode=1, stdout="", stderr="torch.cuda.OutOfMemoryError: CUDA out of memory")
        sdir = out_d / "inference_samples"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "sample_0_generated.cif").write_text("data_x\n#\n", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with patch.object(m1a.subprocess, "run", side_effect=_fake_rfd4_oom_then_ok):
        cifs = m1a._run_rfd4_m1a_branch(
            spec_yaml=spec_yaml,
            out_base=tmp_path / "gen",
            branch_tag="kn",
            use_plain_gen_dir=False,
            num_replicates=1,
            batch_size=2,
            seed=4101,
            rfd4_gen="rfd4-generate",
            rfd4_dir=str(tmp_path),
            rfd4_data=str(tmp_path),
        )
    assert seen_run_names == ["w10_m1a_kn_bs2", "w10_m1a_kn_bs1"]
    assert len(cifs) == 1

    # Verify cmd_stage_m1a_gen_mpnn raises RuntimeError when 0 CIFs are returned (never silently exits 0)
    fb_cif = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
    a2_cif = REPO_ROOT / "colab" / "inputs" / "arm2_a3g3f_model.cif"
    if not (fb_cif.exists() and a2_cif.exists()):
        pytest.skip("full_bare_model.cif / arm2_a3g3f_model.cif not staged locally")
    args = SimpleNamespace(
        run=str(tmp_path / "run_empty"),
        full_bare_cif=str(fb_cif),
        arm2_a3g3f_cif=str(a2_cif),
        branch_mode="kn_only",
        num_replicates=1,
        batch_size=1,
        rfd4_seed=4101,
        seg_min=115,
        seg_max=135,
        max_bbs=6,
        rfd4_gen="rfd4-generate",
        rfd4_dir=str(tmp_path),
        rfd4_data=str(tmp_path),
        mpnn_py=sys.executable,
        mpnn_dir=str(tmp_path),
        lig_mpnn_ckpt=str(tmp_path / "lig.pt"),
        sc_mpnn_ckpt=str(tmp_path / "sc.pt"),
    )
    with patch.object(m1a, "verify_rfd4_annotated_cif_roundtrip", return_value={"n_atoms": 1}), patch.object(
        m1a, "_run_rfd4_m1a_branch", return_value=[]
    ):
        with pytest.raises(RuntimeError, match="produced 0"):
            m1a.cmd_stage_m1a_gen_mpnn(args)
