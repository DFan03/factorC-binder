"""Unit tests for Wave 10 Step-1 M2 Rescue Pipeline (`099` R27 shave + `052` clash shave & conditional evo)."""
from __future__ import annotations

import ast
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
import n624_wave10_dryrun as w10  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_m2_v3b as v3b  # noqa: E402
import n624_wave10_m2_v3b_rescue as rsc  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
SERVER_SH = REPO_ROOT / "scripts" / "server" / "run_n624_wave10_m2_v3b_rescue.sh"

# 79-aa synthetic 099 with exact local pos 25..29 = ELRFT (R27N -> NFT sequon!) and pos 55 = E, net_charge = -4
SEQ_099_WT = (
    "SELEELYRKGIELLAEKLNDEEAK"   # 1..24  (K=3, R=1, D=1, E=6)
    "ELRFT"                      # 25..29 (R at 27, F at 28, T at 29 -> R27N creates NFT!)
    "GLAEVLYKQDKEGLKELIKELEEKL"  # 30..54
    "E"                          # 55     (E55)
    "AALSVAETVSYLGLVEVSLLSGAA"   # 56..79
)
assert len(SEQ_099_WT) == 79
assert SEQ_099_WT[24:29] == "ELRFT"
assert SEQ_099_WT[54] == "E"
assert w10.count_seq_hygiene(SEQ_099_WT)["hygiene_000_ok"] == 1

# 87-aa synthetic 052 (all-beta, 0/0/0, net_charge = -7, res 14 = K (R_gly), res 35 = S (R_loop))
SEQ_052_WT = (
    "SELEEALVDGIEG"              # 1..13
    "K"                          # 14 (R_gly)
    "AEELVDSAEVTEGDEALVSK"       # 15..34
    "S"                          # 35 (R_loop)
    "GEELVDTELVAKGEELVDAEVTLGDEALVSKGEELVDTELVAEGEALVSAAA"  # 36..87
)
assert len(SEQ_052_WT) == 87
assert SEQ_052_WT[13] == "K" and SEQ_052_WT[34] == "S"
assert w10.count_seq_hygiene(SEQ_052_WT)["hygiene_000_ok"] == 1
assert rsc.compute_net_charge(SEQ_052_WT) <= -7


def _write_mini_cif(path: Path, atoms: list[dict], block: str = "syn") -> Path:
    lines = [
        f"data_{block}", "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_alt_id", "_atom_site.label_comp_id", "_atom_site.label_asym_id",
        "_atom_site.label_entity_id", "_atom_site.label_seq_id", "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
    ]
    chains: dict[str, int] = {}
    for serial, a in enumerate(atoms, 1):
        ch = str(a["chain"])
        ent = chains.setdefault(ch, len(chains) + 1)
        grp = str(a.get("group") or ("HETATM" if ch not in ("A", "B") else "ATOM"))
        rnum = int(a["resnum"])
        lseq = str(rnum) if grp == "ATOM" else "."
        xyz = np.asarray(a["xyz"], dtype=np.float64)
        lines.append(
            f"{grp} {serial} {a['el']} {a['atom']} . {a['comp']} {ch} {ent} {lseq} ? "
            f"{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1.00 88.00 {rnum} {a['comp']} {ch} {a['atom']} 1"
        )
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build_synthetic_factor_c_refs(tmp_path: Path) -> tuple[str, Path, Path, Path, list[dict], list[dict]]:
    """Build deterministic full_bare (994 aa) + arm2_a3g3f CIFs & JSON with exact V3B Cys counts & 3D coords."""
    rng = np.random.default_rng(7)
    aa_no_c = "ADEFGHIKLMNPQRSTVWY"
    fb_chars = [aa_no_c[int(i)] for i in rng.integers(0, len(aa_no_c), size=994)]
    # Exact expected Cys counts: 6 Cys in 411..548 (CTLD), 8 Cys in 549..726 (S4+S5)
    for idx in (415, 425, 435, 445, 455, 465):
        fb_chars[idx - 1] = "C"
    for idx in (555, 565, 575, 585, 615, 625, 680, 690):
        fb_chars[idx - 1] = "C"
    fb_chars[497] = "N"  # N523
    fb_chars[598] = "N"  # N624
    fb_seq = "".join(fb_chars)
    assert len(fb_seq) == 994

    fb_json = tmp_path / "full_bare_data.json"
    fb_json.write_text(
        json.dumps(
            {
                "name": "fb",
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": fb_seq,
                            "unpairedMsa": f">q\n{fb_seq}\n>h1\n{fb_seq}\n",
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    fb_atoms: list[dict] = []
    for r in range(1, 995):
        comp = w10.AA1_TO_3[fb_seq[r - 1]]
        if 411 <= r <= 548:
            # CTLD placed far at negative x (-80..-25) so N523 (498) is >= 45 A from binder
            x = -80.0 + (r - 411) * 0.4
            y = -15.0 + 4.0 * math.sin(r * 0.3)
            z = 4.0 * math.cos(r * 0.3)
        elif 630 <= r <= 669:
            # Disordered Sushi5 loop offset in -y
            x = (r - 549) * 0.8
            y = -12.0 + 2.0 * math.sin(r * 0.4)
            z = 2.0 * math.cos(r * 0.4)
        else:
            x = (r - 549) * 0.8
            y = 4.0 * math.sin(r * 0.3)
            z = 4.0 * math.cos(r * 0.3)
        fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": comp, "atom": "CA", "el": "C", "xyz": np.array([x, y, z])})
        if r == v3b.FB_N624_POS:
            fb_atoms.append({"group": "ATOM", "chain": "A", "resnum": r, "comp": "ASN", "atom": "ND2", "el": "N", "xyz": np.array([x, y - 4.0, z + 4.0])})
    fb_cif = _write_mini_cif(tmp_path / "full_bare.cif", fb_atoms, block="fb")

    # arm2_a3g3f CIF: Chain A Sushi4 (res 139..201 corresponding to fb 549..611) + 12 sugar chains C..N near N624
    fb_ca = {int(a["resnum"]): a["xyz"] for a in fb_atoms if a["atom"] == "CA"}
    arm2_atoms: list[dict] = []
    for loc_r, fb_r in zip(range(cc.ARM2_S4_RANGE[0], cc.ARM2_S4_RANGE[1] + 1), range(v3b.FB_S4_RANGE[0], v3b.FB_S4_RANGE[1] + 1)):
        arm2_atoms.append(
            {
                "group": "ATOM", "chain": "A", "resnum": loc_r,
                "comp": w10.AA1_TO_3[fb_seq[fb_r - 1]], "atom": "CA", "el": "C",
                "xyz": fb_ca[fb_r].copy(),
            }
        )
    gly_anchor = fb_ca[v3b.FB_N624_POS] + np.array([0.0, 2.0, 14.0])
    for idx_g, cid in enumerate(cc.A3G3F_ALL_SUGAR_CHAINS):
        arm2_atoms.append(
            {
                "group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C",
                "xyz": gly_anchor + np.array([idx_g * 0.3, 0.0, 0.0]),
            }
        )
    arm2_cif = _write_mini_cif(tmp_path / "arm2_a3g3f.cif", arm2_atoms, block="arm2")
    return fb_seq, fb_json, fb_cif, arm2_cif, fb_atoms, arm2_atoms


def test_099_r27_panel_forbids_r27n_sequon_and_enforces_000() -> None:
    """Verify R27N is strictly forbidden (local ELRFT -> NFT sequon) and R27{Q,K,H,S,T,A} are all 0/0/0 clean."""
    rows = {rsc.PARENT_099_WT: {"design_id": rsc.PARENT_099_WT, "sequence": SEQ_099_WT}}

    # Hard guard: requesting R27N MUST raise ValueError!
    with pytest.raises(ValueError, match="Forbidden amino acid 'N'"):
        rsc.build_099_r27_panel(rows, mutant_aas=("Q", "N"))
    with pytest.raises(ValueError, match="Forbidden amino acid 'C'"):
        rsc.build_099_r27_panel(rows, mutant_aas=("C",))
    with pytest.raises(ValueError, match="Forbidden amino acid 'P'"):
        rsc.build_099_r27_panel(rows, mutant_aas=("P",))

    panel = rsc.build_099_r27_panel(rows, max_seqs=8)
    assert len(panel) == 8  # E55Q baseline + 6 E55Q R27{Q,K,H,S,T,A} + E55D_R27Q
    ids = [r["design_id"] for r in panel]
    assert rsc.PARENT_099_E55Q in ids
    for aa in ("Q", "K", "H", "S", "T", "A"):
        assert f"{rsc.PARENT_099_E55Q}_R27{aa}" in ids
    assert f"{rsc.PARENT_099_E55D}_R27Q" in ids
    assert all("R27N" not in d for d in ids)

    # Every generated sequence passes strict 0 Cys / 0 Pro / 0 sequon and R27Q deepens net charge by -1
    for r in panel:
        hyg = w10.count_seq_hygiene(r["sequence"])
        assert hyg["hygiene_000_ok"] == 1
        assert hyg["cys_cnt"] == 0 and hyg["pro_cnt"] == 0 and hyg["sequon_cnt"] == 0
    by_id = {r["design_id"]: r for r in panel}
    assert by_id[f"{rsc.PARENT_099_E55Q}_R27Q"]["net_charge"] == by_id[rsc.PARENT_099_E55Q]["net_charge"] - 1


def test_052_auto_clash_inspection_and_shave_panel_filters(tmp_path: Path) -> None:
    """Verify auto-detection of R_gly (<3.0 A) & R_loop (<2.5 A), 0/0/0 filter, net_charge <= -2, and <=12 cap."""
    fb_seq, _, fb_cif, arm2_cif, fb_atoms, arm2_atoms = _build_synthetic_factor_c_refs(tmp_path)
    fb_ca = {int(a["resnum"]): a["xyz"] for a in fb_atoms if a["atom"] == "CA"}
    gly_fb = rsc._project_arm2_a3g3f_to_full_bare(fb_atoms, arm2_atoms)

    # Construct synthetic 052 primary CIF (Chain A = 549..726 numbered 1..178, Chain B = 87 aa SEQ_052_WT)
    a_atoms = [
        {
            "group": "ATOM", "chain": "A", "resnum": r - 548,
            "comp": w10.AA1_TO_3[fb_seq[r - 1]], "atom": "CA", "el": "C",
            "xyz": fb_ca[r].copy(),
        }
        for r in range(549, 727)
    ]
    b_atoms: list[dict] = []
    for i, aa1 in enumerate(SEQ_052_WT, 1):
        if i == 14:
            # Place res 14 at 2.4 A from grafted A3G3F -> must be detected as R_gly!
            pt = gly_fb[0] + np.array([0.0, 2.4, 0.0])
        elif i == 35:
            # Place res 35 at 2.1 A from holo loop res 645 (local 97) -> must be detected as R_loop!
            pt = fb_ca[645] + np.array([0.0, 2.1, 0.0])
        else:
            pt = np.array([25.0 + (i % 10) * 1.5, 20.0 + (i // 10) * 1.5, 2.0])
        b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa1], "atom": "CA", "el": "C", "xyz": pt})
    cif_052 = _write_mini_cif(tmp_path / "052_primary_s1_model.cif", a_atoms + b_atoms, block="052")

    insp = rsc.inspect_052_clashes(cif_052, fb_atoms, arm2_atoms)
    assert insp["align_rmsd"] < 0.01
    assert insp["r_gly_resnums"] == [14]
    assert insp["r_loop_resnums"] == [35]
    assert insp["total_gly_clash_atoms"] == 1
    assert insp["total_loop_clash_atoms"] == 1

    panel = rsc.build_052_shave_panel(SEQ_052_WT, insp, max_seqs=12, max_net_charge=-2)
    assert 8 <= len(panel) <= 12
    ids = [r["design_id"] for r in panel]
    assert ids[0] == rsc.PARENT_052_ID
    assert f"{rsc.PARENT_052_ID}_K14A" in ids
    assert f"{rsc.PARENT_052_ID}_S35A" in ids
    assert f"{rsc.PARENT_052_ID}_S35G" in ids
    assert f"{rsc.PARENT_052_ID}_K14A_S35A" in ids
    for r in panel:
        assert w10.count_seq_hygiene(r["sequence"])["hygiene_000_ok"] == 1
        assert rsc.compute_net_charge(r["sequence"]) <= -2

    # Verify net_charge <= -2 filter rejects neutralizing an acidic residue when WT net_charge == -2
    borderline_seq = "A" * 13 + "D" + "A" * 20 + "S" + "A" * 14 + "D" + "A" * 37  # net = -2, pos14=D, pos35=S
    assert rsc.compute_net_charge(borderline_seq) == -2
    p_bord = rsc.build_052_shave_panel(borderline_seq, insp, max_seqs=12, max_net_charge=-2)
    # Any D14->{A,S,G,T,Q} makes net_charge = -1 > -2 and MUST be filtered out!
    assert all("D14" not in r["design_id"] for r in p_bord)
    assert all(rsc.compute_net_charge(r["sequence"]) <= -2 for r in p_bord)


def test_stage2_conditional_evo_trigger_and_step10_abort(tmp_path: Path) -> None:
    """Verify Stage 2 trigger rule, exposed-basic+R_gly mutable set, Step-10 abort, and CTLD-clearing success."""
    fb_seq, fb_json, fb_cif, arm2_cif, fb_atoms, arm2_atoms = _build_synthetic_factor_c_refs(tmp_path)
    tgts = v3b._load_arm_targets(fb_json, v3b.ARM_V3B)

    # Trigger check: already passed -> False
    trig_no, _ = rsc.should_trigger_052_stage2_evo(
        [{"design_id": "d1", "parent_backbone_id": rsc.BB_052, "glyco_s1_ipTM": 0.80, "a3g3f_glycan_clash_3A": 0, "ctld_comp_ipTM": 0.78, "fusion_ctld_c45": 0}]
    )
    assert trig_no is False

    # Build a synthetic seed CIF with multi-atom exposed K/R positions & buried core
    fb_ca = {int(a["resnum"]): a["xyz"] for a in fb_atoms if a["atom"] == "CA"}
    a_atoms = [{"group": "ATOM", "chain": "A", "resnum": r - 548, "comp": w10.AA1_TO_3[fb_seq[r - 1]], "atom": "CA", "el": "C", "xyz": fb_ca[r].copy()} for r in range(549, 727)]
    b_atoms: list[dict] = []
    for i, aa in enumerate(SEQ_052_WT, 1):
        base = np.array([25.0 + i * 3.8, 25.0, 2.0])
        b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": "CA", "el": "C", "xyz": base})
        if aa in ("K", "R"):
            for k_off, aname in enumerate(("CB", "CG", "CD", "CE", "NZ"), 1):
                b_atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": aname, "el": "N" if aname == "NZ" else "C", "xyz": base + np.array([0.0, k_off * 1.5, 0.0])})
    seed_cif = _write_mini_cif(tmp_path / "seed_052_glyco.cif", a_atoms + b_atoms, block="seed052")

    seed_row = {
        "design_id": f"{rsc.PARENT_052_ID}_K14A", "parent_backbone_id": rsc.BB_052,
        "sequence": SEQ_052_WT[:13] + "A" + SEQ_052_WT[14:],
        "glyco_s1_ipTM": 0.78, "glyco_ipSAE": 0.45, "a3g3f_glycan_clash_3A": 0,
        "ctld_comp_ipTM": 0.30, "ctld_comp_ipSAE": 0.10, "fusion_ctld_c45": 25,
        "glyco_s1_cif": str(seed_cif),
    }
    trig_yes, picked = rsc.should_trigger_052_stage2_evo([seed_row])
    assert trig_yes is True and picked is not None and picked["design_id"] == seed_row["design_id"]

    class _MockEvoAF3:
        def __init__(self, clear_on_step: int | None):
            self.clear_on_step = clear_on_step
            self.calls = 0

        def predict_json(self, payload, out_dir: Path, job_name: str):
            self.calls += 1
            out_dir.mkdir(parents=True, exist_ok=True)
            t_seq = payload["sequences"][0]["protein"]["sequence"]
            b_seq = payload["sequences"][1]["protein"]["sequence"]
            fb_start = 411 if len(t_seq) == 316 else 549
            aa_list = [
                {"group": "ATOM", "chain": "A", "resnum": r_loc, "comp": w10.AA1_TO_3[fb_seq[fb_start + r_loc - 2]], "atom": "CA", "el": "C", "xyz": fb_ca[fb_start + r_loc - 1].copy()}
                for r_loc in range(1, len(t_seq) + 1)
            ]
            cleared = (self.clear_on_step is not None) and (self.calls >= self.clear_on_step)
            if cleared:
                # Place binder cleanly near Sushi4+Sushi5_core (ctld=0, gly=0)
                ba_list = [{"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": "CA", "el": "C", "xyz": fb_ca[560 + (i % 15)] + np.array([0.0, 3.8, 0.0])} for i, aa in enumerate(b_seq, 1)]
                ip = 0.80
            else:
                # Flip binder onto CTLD (res 450) -> fusion_ctld_c45 > 0!
                ba_list = [{"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": "CA", "el": "C", "xyz": fb_ca[450 + (i % 15)] + np.array([0.0, 3.5, 0.0])} for i, aa in enumerate(b_seq, 1)]
                ip = 0.25
            ligs = [e["ligand"]["id"] for e in payload["sequences"] if "ligand" in e]
            g_list = [{"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": np.array([80.0, 80.0, 80.0])} for cid in ligs]
            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", aa_list + ba_list + g_list, block=job_name)
            n_ch = len(payload["sequences"])
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            pm[0][1] = pm[1][0] = ip
            sm = {"iptm": ip, "ptm": 0.86, "chain_iptm": [ip] * n_ch, "chain_pair_iptm": pm}
            cf = {"atom_chain_ids": [a["chain"] for a in aa_list + ba_list + g_list], "atom_plddts": [88.0] * len(aa_list + ba_list + g_list), "token_chain_ids": ["A", "B"], "pae": [[1.0, 1.0], [1.0, 1.0]]}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cp, sm, cf

    # (a) Never clears CTLD -> must abort cleanly at step 10!
    best_a, trace_a, dec_a = rsc.run_052_directed_evolution(
        runner=_MockEvoAF3(clear_on_step=None), rescue_dir=tmp_path / "evo_abort",
        seed_row=seed_row, r_gly_resnums=[14], tgts=tgts,
        full_bare_atoms=fb_atoms, arm2_atoms=arm2_atoms, max_steps=15, abort_step=10, seed=4201,
    )
    assert best_a is None
    assert dec_a["aborted_at_step10"] is True and dec_a["steps_run"] == 10 and len(trace_a) == 10
    assert dec_a["ctld_cleared"] is False

    # (b) Clears CTLD at step 3 -> succeeds and returns evolved clean candidate!
    best_b, trace_b, dec_b = rsc.run_052_directed_evolution(
        runner=_MockEvoAF3(clear_on_step=3), rescue_dir=tmp_path / "evo_pass",
        seed_row=seed_row, r_gly_resnums=[14], tgts=tgts,
        full_bare_atoms=fb_atoms, arm2_atoms=arm2_atoms, max_steps=6, abort_step=10, seed=4201,
    )
    assert best_b is not None and dec_b["ctld_cleared"] is True and dec_b["aborted_at_step10"] is False
    assert best_b["fusion_ctld_c45"] == 0 and w10.count_seq_hygiene(best_b["sequence"])["hygiene_000_ok"] == 1


def test_e2e_rescue_gpu_reglyco_and_argon_audit_2bb_pass_vs_1bb_fail(tmp_path: Path) -> None:
    """Exercise single-runner GPU -> ReGlyco -> Argon `--check-round --profile m2_anchor --min-pass-count 2` (PASS & FAIL)."""
    fb_seq, fb_json, fb_cif, arm2_cif, fb_atoms, arm2_atoms = _build_synthetic_factor_c_refs(tmp_path)
    fb_ca = {int(a["resnum"]): a["xyz"] for a in fb_atoms if a["atom"] == "CA"}
    gly_fb = rsc._project_arm2_a3g3f_to_full_bare(fb_atoms, arm2_atoms)

    # Seed beta2_run with 099_E55Q + 052_sa_s10_1 and 052_primary_s1_model.cif
    beta2_run = tmp_path / "beta2_run"
    a_s4s5 = [{"group": "ATOM", "chain": "A", "resnum": r - 548, "comp": w10.AA1_TO_3[fb_seq[r - 1]], "atom": "CA", "el": "C", "xyz": fb_ca[r].copy()} for r in range(549, 727)]
    b_052_prim = []
    for i, aa1 in enumerate(SEQ_052_WT, 1):
        pt = (gly_fb[0] + np.array([0.0, 2.4, 0.0])) if i == 14 else ((fb_ca[645] + np.array([0.0, 2.1, 0.0])) if i == 35 else np.array([25.0 + (i % 10) * 1.5, 20.0 + (i // 10) * 1.5, 2.0]))
        b_052_prim.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa1], "atom": "CA", "el": "C", "xyz": pt})
    cif_052_p = _write_mini_cif(beta2_run / "polish" / "af3_primary" / f"{rsc.PARENT_052_ID}_primary_s1_model.cif", a_s4s5 + b_052_prim, block="052p")
    e55q_seq = SEQ_099_WT[:54] + "Q" + SEQ_099_WT[55:]
    w10.write_lineage_tsv(
        beta2_run / "polish" / "step_a" / "step_a_primary_triage.tsv",
        [
            {"design_id": rsc.PARENT_099_WT, "parent_backbone_id": rsc.BB_099, "sequence": SEQ_099_WT},
            {"design_id": rsc.PARENT_099_E55Q, "parent_backbone_id": rsc.BB_099, "sequence": e55q_seq},
            {"design_id": rsc.PARENT_052_ID, "parent_backbone_id": rsc.BB_052, "sequence": SEQ_052_WT, "primary_cif": str(cif_052_p)},
        ],
    )

    tracker = {"live": 0, "peak": 0}

    class _FakeJax:
        def clear_caches(self):
            pass

    class _MockAF3HotRunner:
        def __init__(self, **kwargs):
            tracker["live"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["live"])
            self._jax = _FakeJax()
            self._model_params = object()
            self._jitted_apply = object()
            self._device = object()

        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            seqs = payload["sequences"]
            is_apo = len(seqs) == 1
            is_hd = len(seqs) == 2 and "_homodimer_" in job_name
            is_ctl = "_r5_ctl" in job_name
            b_seq = seqs[0]["protein"]["sequence"] if is_apo else seqs[1]["protein"]["sequence"]
            atoms: list[dict] = []
            if not is_apo and not is_hd:
                t_seq = seqs[0]["protein"]["sequence"]
                fb_start = 411 if len(t_seq) == 316 else 549
                for r_loc in range(1, len(t_seq) + 1):
                    fb_r = fb_start + r_loc - 1
                    atoms.append({"group": "ATOM", "chain": "A", "resnum": r_loc, "comp": w10.AA1_TO_3[fb_seq[fb_r - 1]], "atom": "CA", "el": "C", "xyz": fb_ca[fb_r].copy()})

            # Place binder radially outward at r=7.8 (3.8 A from S4 555..575 & S5c 612..628), C-term <=22 A to N624, 0 clashes!
            shift = np.array([0.0, 90.0, 90.0]) if is_ctl else np.zeros(3)
            n_b = len(b_seq)
            for i, aa1 in enumerate(b_seq, 1):
                if i <= 15:
                    tr = 555 + i
                    pt = np.array([(tr - 549) * 0.8, 7.8 * math.sin(tr * 0.3), 7.8 * math.cos(tr * 0.3)])
                elif i <= 25:
                    tr = 612 + (i - 15)
                    pt = np.array([(tr - 549) * 0.8, 7.8 * math.sin(tr * 0.3), 7.8 * math.cos(tr * 0.3)])
                elif i == n_b:
                    # C-terminus exposed & directed toward N624 glycan (~20 A from gly_cent, >> 50 A from N523)
                    pt = gly_fb.mean(axis=0) + np.array([15.0, 12.0, 0.0])
                else:
                    # Compact globular core (~14 A above S4/S5, clear of all chains)
                    ang = i * 0.65
                    pt = fb_ca[580] + np.array([6.0 * math.cos(ang), 14.0 + 3.0 * math.sin(ang), 4.0 * math.cos(ang * 0.5)])
                atoms.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa1], "atom": "CA", "el": "C", "xyz": pt + shift})

            ligs = [e["ligand"]["id"] for e in seqs if "ligand" in e]
            for idx_g, cid in enumerate(ligs):
                atoms.append({"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": gly_fb[idx_g].copy()})

            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", atoms, block=job_name)
            n_ch = len(seqs)
            ip = 0.09 if (is_ctl or is_hd) else (0.0 if is_apo else 0.84)
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            if n_ch >= 2:
                pm[0][1] = pm[1][0] = ip
            sm = {"iptm": ip, "ptm": 0.89, "chain_iptm": [ip] * n_ch, "chain_pair_iptm": pm}
            pae_val = 25.0 if (is_ctl or is_hd) else 0.8
            cf = {
                "atom_chain_ids": [a["chain"] for a in atoms],
                "atom_plddts": [88.0] * len(atoms),
                "token_chain_ids": ["A"] * 25 + ["B"] * 25,
                "pae": [[pae_val] * 50 for _ in range(50)],
            }
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cp, sm, cf

    orig_rel = m1a._release_af3_runner

    def _track_rel(r):
        if getattr(r, "_model_params", None) is not None:
            tracker["live"] = max(0, tracker["live"] - 1)
        orig_rel(r)

    def _mock_reglyco(rows, **_kwargs):
        out = []
        for r in rows:
            rr = dict(r)
            rr["reglyco_n624_accept"] = 0.92
            rr["reglyco_n523_accept"] = 0.96
            rr["reglyco_both_ok"] = 1
            out.append(rr)
        return out

    run_dir = tmp_path / "run_rescue"
    args = SimpleNamespace(
        run=str(run_dir), beta2_run=str(beta2_run), polish_run="",
        full_bare_cif=str(fb_cif), full_bare_json=str(fb_json), arm2_a3g3f_cif=str(arm2_cif),
        jax_cache_dir=str(tmp_path / "jax_cache"), include_099_r27_panel=True,
        max_099_seqs=3, max_052_seqs=3, evo_max_steps=5, evo_abort_step=3, evo_seed=4201,
        val_per_bb=1, reglyco_bin="reglyco", reglyco_glycans="g.tsv", reglyco_cache="cache", jobs=2,
    )

    with patch.object(hall_pred, "AF3HotRunner", _MockAF3HotRunner), patch.object(
        m1a, "_release_af3_runner", side_effect=_track_rel
    ), patch.object(
        cc, "compute_globularity_metrics",
        return_value={"globularity_ok": 1, "rg_norm": 2.1, "n_ss_segments": 6, "max_single_helix_frac": 0.0},
    ), patch.object(
        v3b.v3, "compute_anchor_bsa_total", return_value=1450.0
    ), patch.object(
        rec, "_run_reglyco_on_m2_rows", side_effect=_mock_reglyco
    ):
        assert rsc.cmd_stage_rescue_gpu(args) == 0
        assert rsc.cmd_stage_rescue_reglyco(args) == 0
        assert rsc.cmd_stage_report(args) == 0

    # Strictly 1 live AF3HotRunner, cleanly released!
    assert tracker["peak"] == 1 and tracker["live"] == 0

    prom_tsv = run_dir / "m2_v3b_promoted.tsv"
    prom = gb.read_tsv(prom_tsv)
    passers = [r for r in prom if r["is_ctl"] != "1" and r["m2_v3b_pass"] == "1"]
    ctls = [r for r in prom if r["is_ctl"] == "1"]
    assert len(passers) == 2 and {r["parent_backbone_id"] for r in passers} == {rsc.BB_099, rsc.BB_052}
    assert len(ctls) == 2

    # Argon Gate: 2-BB PASS (099 + 052 + 2 r5_ctl) -> ACCEPTED (exit 0)!
    p_pass = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(prom_tsv), "--profile", "m2_anchor", "--min-pass-count", "2",
            "--check-sequences", str(prom_tsv), "--name-col", "design_id", "--forbid-sequon",
        ],
        capture_output=True, text=True,
    )
    assert p_pass.returncode == 0, f"Expected ACCEPTED (0), got {p_pass.returncode}:\n{p_pass.stdout}\n{p_pass.stderr}"
    assert "VERDICT: ACCEPTED" in p_pass.stdout

    # Argon Gate: Single-BB ONLY (099 + 2 r5_ctl) -> ROUND_FAILED (exit 2)!
    single_bb_tsv = tmp_path / "single_bb_promoted.tsv"
    w10.write_lineage_tsv(
        single_bb_tsv,
        [r for r in prom if r["is_ctl"] == "1" or r["parent_backbone_id"] == rsc.BB_099],
    )
    p_fail = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT),
            "--check-round", str(single_bb_tsv), "--profile", "m2_anchor", "--min-pass-count", "2",
        ],
        capture_output=True, text=True,
    )
    assert p_fail.returncode == 2, f"Expected ROUND_FAILED (2), got {p_fail.returncode}:\n{p_fail.stdout}\n{p_fail.stderr}"
    assert "VERDICT: ROUND_FAILED" in p_fail.stdout


def test_dry_check_bash_syntax_ast_attrs_and_privacy_audit(tmp_path: Path) -> None:
    """Verify `--dry-check`, `bash -n`, zero missing imported attributes, and zero privacy leaks."""
    assert rsc.main(["--dry-check", "--run", str(tmp_path / "run")]) == 0

    p_sh = subprocess.run(["bash", "-n", str(SERVER_SH)], capture_output=True, text=True)
    assert p_sh.returncode == 0, p_sh.stderr

    # AST attribute check on n624_wave10_m2_v3b_rescue.py
    src = (DESIGN_DIR / "n624_wave10_m2_v3b_rescue.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                alias = a.asname or a.name
                if hasattr(rsc, alias):
                    mods[alias] = getattr(rsc, alias)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                alias = a.asname or a.name
                if hasattr(rsc, alias):
                    mods[alias] = getattr(rsc, alias)
    missing = [
        (node.lineno, f"{node.value.id}.{node.attr}")
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in mods
        and not hasattr(mods[node.value.id], node.attr)
    ]
    assert missing == [], f"Missing imported attributes: {missing}"

    p_priv = subprocess.run(
        [
            sys.executable, str(ARGON_AUDIT), "--check-privacy",
            str(DESIGN_DIR / "n624_wave10_m2_v3b_rescue.py"),
            str(SERVER_SH),
            str(REPO_ROOT / "tests" / "test_n624_wave10_m2_v3b_rescue.py"),
        ],
        capture_output=True, text=True,
    )
    assert p_priv.returncode == 0, f"privacy audit failed:\n{p_priv.stdout}\n{p_priv.stderr}"


def test_argon_fixes_high_charge_wt_evo_stepdown_wt_ctld_advance_and_loop_s(tmp_path: Path) -> None:
    """Regressions for Argon fixes 1-3: high-charge WT + evo step-down, 052 WT always advances to CTLD, SHAVE_LOOP_AAS has S."""
    # Fix 3: SHAVE_LOOP_AAS contains "S" and generates R_loop->S when WT at R_loop != S
    assert "S" in rsc.SHAVE_LOOP_AAS
    seq_t35 = SEQ_052_WT[:34] + "T" + SEQ_052_WT[35:]
    insp_t35 = {"r_gly_resnums": [14], "r_loop_resnums": [35]}
    p_t35 = rsc.build_052_shave_panel(seq_t35, insp_t35, max_seqs=12, max_net_charge=-2)
    assert any("T35S" in r["design_id"] for r in p_t35)

    # Fix 1a: wt_net_charge > -2 (e.g. +2) MUST still include WT + shaves with net_charge <= +2
    seq_pos2 = "A" * 10 + "K" + "A" * 2 + "K" + "A" * 19 + "T" + "A" * 10 + "K" + "A" * 10 + "D" + "A" * 31  # K=3, D=1 -> net=+2
    assert len(seq_pos2) == 87 and rsc.compute_net_charge(seq_pos2) == 2
    p_pos2 = rsc.build_052_shave_panel(seq_pos2, insp_t35, max_seqs=12, max_net_charge=-2)
    assert len(p_pos2) >= 2
    assert p_pos2[0]["sequence_track"] == "rescue_052_wt" and p_pos2[0]["design_id"] == rsc.PARENT_052_ID
    assert all(rsc.compute_net_charge(r["sequence"]) <= 2 for r in p_pos2[1:])

    # Fix 1b: wt_net == -2 with ONLY acidic R_gly (no R_loop) -> falls back to wt_net + 1 (-1) so shaves survive!
    seq_acid_only = "A" * 13 + "D" + "A" * 20 + "D" + "A" * 52  # net = -2, pos14=D, no R_loop
    assert rsc.compute_net_charge(seq_acid_only) == -2
    p_acid = rsc.build_052_shave_panel(seq_acid_only, {"r_gly_resnums": [14], "r_loop_resnums": []}, max_seqs=12, max_net_charge=-2)
    assert len(p_acid) > 1 and any("D14A" in r["design_id"] for r in p_acid)

    # Fix 1c + Fix 2: evo monotonic charge step-down from +2 without deadlock AND 052 WT always advances to CTLD even with static clash > 0
    fb_seq, fb_json, fb_cif, arm2_cif, fb_atoms, arm2_atoms = _build_synthetic_factor_c_refs(tmp_path)
    tgts = v3b._load_arm_targets(fb_json, v3b.ARM_V3B)
    fb_ca = {int(a["resnum"]): a["xyz"] for a in fb_atoms if a["atom"] == "CA"}
    gly_fb = rsc._project_arm2_a3g3f_to_full_bare(fb_atoms, arm2_atoms)

    a_atoms = [{"group": "ATOM", "chain": "A", "resnum": r - 548, "comp": w10.AA1_TO_3[fb_seq[r - 1]], "atom": "CA", "el": "C", "xyz": fb_ca[r].copy()} for r in range(549, 727)]
    b_atoms_pos2: list[dict] = []
    for i, aa in enumerate(seq_pos2, 1):
        base = np.array([25.0 + i * 3.8, 25.0, 2.0])
        b_atoms_pos2.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": "CA", "el": "C", "xyz": base})
        if aa in ("K", "R"):
            for k_off, aname in enumerate(("CB", "CG", "CD", "CE", "NZ"), 1):
                b_atoms_pos2.append({"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": aname, "el": "N" if aname == "NZ" else "C", "xyz": base + np.array([0.0, k_off * 1.5, 0.0])})
    seed_cif = _write_mini_cif(tmp_path / "seed_pos2.cif", a_atoms + b_atoms_pos2, block="seedpos2")

    class _MockStepDownAF3:
        def predict_json(self, payload, out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            t_seq = payload["sequences"][0]["protein"]["sequence"]
            b_seq = payload["sequences"][1]["protein"]["sequence"]
            fb_start = 411 if len(t_seq) == 316 else 549
            aa_l = [{"group": "ATOM", "chain": "A", "resnum": r_loc, "comp": w10.AA1_TO_3[fb_seq[fb_start + r_loc - 2]], "atom": "CA", "el": "C", "xyz": fb_ca[fb_start + r_loc - 1].copy()} for r_loc in range(1, len(t_seq) + 1)]
            if "_glyco_s1" in job_name:
                # Deliberately clash with STATIC grafted gly_fb[0] (2.0 A) AND live sugar (2.0 A) to test 052 WT bypass!
                ba_l = [{"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": "CA", "el": "C", "xyz": (gly_fb[0] + np.array([0.0, 2.0, 0.0])) if i == 14 else np.array([25.0 + i * 2.0, 25.0, 2.0])} for i, aa in enumerate(b_seq, 1)]
                ligs = [e["ligand"]["id"] for e in payload["sequences"] if "ligand" in e]
                g_l = [{"group": "HETATM", "chain": cid, "resnum": 1, "comp": "GAL", "atom": "C1", "el": "C", "xyz": gly_fb[idx_g].copy()} for idx_g, cid in enumerate(ligs)]
                ip = 0.50
            else:
                ba_l = [{"group": "ATOM", "chain": "B", "resnum": i, "comp": w10.AA1_TO_3[aa], "atom": "CA", "el": "C", "xyz": fb_ca[450 + (i % 15)] + np.array([0.0, 3.5, 0.0])} for i, aa in enumerate(b_seq, 1)]
                g_l = []
                # Reward lower net charge so monotonic step-down is accepted
                ip = round(0.40 - 0.05 * rsc.compute_net_charge(b_seq), 4)
            cp = _write_mini_cif(out_dir / f"{job_name}_model.cif", aa_l + ba_l + g_l, block=job_name)
            n_ch = len(payload["sequences"])
            pm = [[0.0] * n_ch for _ in range(n_ch)]
            pm[0][1] = pm[1][0] = ip
            sm = {"iptm": ip, "ptm": 0.85, "chain_iptm": [ip] * n_ch, "chain_pair_iptm": pm}
            cf = {"atom_chain_ids": [a["chain"] for a in aa_l + ba_l + g_l], "atom_plddts": [88.0] * len(aa_l + ba_l + g_l), "token_chain_ids": ["A", "B"], "pae": [[1.0, 1.0], [1.0, 1.0]]}
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(sm), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(cf), encoding="utf-8")
            return cp, sm, cf

    mock_r = _MockStepDownAF3()
    # Fix 2: 052 WT MUST have advance_to_ctld == 1 even though a3g3f_glycan_clash_3A > 0 and glyco_s1_ipTM < 0.65!
    wt_gly_ev = rsc._eval_triage_glyco_s1(
        runner=mock_r, rescue_dir=tmp_path / "wt_adv", cand=p_pos2[0], tgts=tgts,
        full_bare_atoms=fb_atoms, arm2_atoms=arm2_atoms,
    )
    assert wt_gly_ev["a3g3f_glycan_clash_3A"] > 0
    assert wt_gly_ev["advance_to_ctld"] == 1

    # Fix 1c: Evo starting from net_charge=+2 steps monotonically down without deadlocking (steps_run > 0)!
    seed_pos2_row = {
        "design_id": "pos2_seed", "parent_backbone_id": rsc.BB_052, "sequence": seq_pos2,
        "glyco_s1_ipTM": 0.75, "glyco_ipSAE": 0.45, "a3g3f_glycan_clash_3A": 0,
        "ctld_comp_ipTM": 0.25, "ctld_comp_ipSAE": 0.10, "fusion_ctld_c45": 20, "glyco_s1_cif": str(seed_cif),
    }
    _, trace_pos2, dec_pos2 = rsc.run_052_directed_evolution(
        runner=mock_r, rescue_dir=tmp_path / "evo_pos2", seed_row=seed_pos2_row,
        r_gly_resnums=[14], tgts=tgts, full_bare_atoms=fb_atoms, arm2_atoms=arm2_atoms,
        max_steps=6, abort_step=10, seed=4201, max_net_charge=-2,
    )
    assert dec_pos2["steps_run"] >= 3
    assert min(int(t["net_charge"]) for t in trace_pos2) <= -2

