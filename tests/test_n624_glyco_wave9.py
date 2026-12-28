#!/usr/bin/env python3
"""Offline unit tests for Wave 9 (`n624_glyco_wave9.py` + `run_n624_glyco_wave9.sh`)."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
TESTS_DIR = REPO_ROOT / "tests"
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave9 as w9  # noqa: E402
import n624_wave9_dual_competition as w9dc  # noqa: E402
import test_n624_glyco_wave6 as tw6  # noqa: E402
import test_n624_glyco_wave8 as tw8  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402


class _Wave9MockAF3Runner:
    """Deterministic offline AF3 mock for Wave 9 (215-aa arm2, N523/N767, A1G0F/A3G0F/A4G2F, mono, His6)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict_json(
        self, payload: dict[str, Any], out_dir: pathlib.Path, job_name: str
    ) -> tuple[pathlib.Path, dict[str, Any], dict[str, Any]]:
        self.calls.append(payload)
        out_dir.mkdir(parents=True, exist_ok=True)
        seqs = payload["sequences"]
        prots = [e["protein"] for e in seqs if "protein" in e]
        ligs = [e["ligand"] for e in seqs if "ligand" in e]
        is_glyco = len(ligs) > 0
        seed_val = int((payload.get("modelSeeds") or [1])[0])
        cif_path = out_dir / f"{job_name}_model.cif"

        if len(prots) == 1:
            b_seq = prots[0]["sequence"]
            lines = [
                "data_mono",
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
                "_atom_site.pdbx_PDB_model_num",
            ]
            aid = 1
            for rn, comp, an, el, (x, y, z) in tw6._helix_binder_coords(b_seq, np.array([0.0, 0.0, 0.0])):
                lines.append(
                    f"ATOM {aid} {el} {an} . {comp} A 1 {rn} ? {x:.3f} {y:.3f} {z:.3f} 1.00 88.00 {rn} {comp} A 1"
                )
                aid += 1
            cif_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cx = structure.load_structure(cif_path, target_chain="A", binder_chain="A")
            n_tok = cx.all_chains["A"].n_res
            n_at = len(cx.all_chains["A"].xyz)
            summary = {"iptm": 0.0, "ptm": 0.85, "ranking_score": 0.85, "chain_iptm": [0.0]}
            conf = {
                "pae": [[2.0] * n_tok for _ in range(n_tok)],
                "token_chain_ids": ["A"] * n_tok,
                "atom_chain_ids": ["A"] * n_at,
                "atom_plddts": [88.0] * n_at,
            }
            (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
            (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
            return cif_path, summary, conf

        t_seq = prots[0]["sequence"]
        b_seq = prots[1]["sequence"]
        t_len = len(t_seq)

        if t_len == 215:
            tw6._make_synthetic_arm2_a3g3f_chair_cif(
                cif_path,
                binder_seq=b_seq,
                binder_mode="good",
                start_res=1,
                end_res=215,
            )
            if not is_glyco:
                kept = [ln for ln in cif_path.read_text(encoding="utf-8").splitlines() if not ln.startswith("HETATM")]
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
            elif len(ligs) == 7:
                keep_cids = set("CDEFGHI")
                kept = [
                    ln for ln in cif_path.read_text(encoding="utf-8").splitlines()
                    if not (ln.startswith("HETATM") and ln.split()[6] not in keep_cids)
                ]
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
            elif len(ligs) == 9:
                keep_cids = set("CDEFGHIJK")
                kept = [
                    ln for ln in cif_path.read_text(encoding="utf-8").splitlines()
                    if not (ln.startswith("HETATM") and ln.split()[6] not in keep_cids)
                ]
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
            elif len(ligs) == 11:
                keep_cids = set("CDEFGHIJKLM")
                kept = [
                    ln for ln in cif_path.read_text(encoding="utf-8").splitlines()
                    if not (ln.startswith("HETATM") and ln.split()[6] not in keep_cids)
                ]
                cif_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
        else:
            tw6._make_synthetic_arm2_a3g3f_chair_cif(
                cif_path,
                binder_seq=b_seq,
                binder_mode="far",
                start_res=130,
                end_res=215,
            )

        cx = structure.load_structure(cif_path)
        token_chains: list[str] = []
        atom_chains: list[str] = []
        atom_plddts: list[float] = []
        for cid in sorted(cx.all_chains):
            ch = cx.all_chains[cid]
            if cid in ("A", "B"):
                token_chains.extend([cid] * ch.n_res)
            else:
                token_chains.extend([cid] * len(ch.xyz))
            atom_chains.extend([cid] * len(ch.xyz))
            atom_plddts.extend([87.0 if cid == "B" else 85.0] * len(ch.xyz))

        # Reward D/E/K/R/Q mutations at 75/77/82/90/92 for lower N523 in mock
        n_de = sum(1 for i in (74, 76, 81, 89, 91) if i < len(b_seq) and b_seq[i] in ("D", "E", "K", "R", "Q"))
        seed_jitter = 0.01 * (seed_val - 1)
        if t_len != 215:
            # Decoy N523 or N767
            iptm_b = max(0.12, 0.38 - 0.04 * n_de) + 0.5 * seed_jitter
            pae_val = 19.0
        elif not is_glyco:
            iptm_b = 0.14 + 0.5 * seed_jitter
            pae_val = 15.0
        elif len(ligs) == 7:
            iptm_b = 0.42
            pae_val = 9.0
        elif len(ligs) == 9:
            iptm_b = 0.58
            pae_val = 5.0
        elif len(ligs) == 11:
            iptm_b = 0.62
            pae_val = 4.2
        else:
            iptm_b = min(0.88, 0.66 + 0.015 * n_de + seed_jitter)
            pae_val = 2.5

        n_tok = len(token_chains)
        pae = np.full((n_tok, n_tok), pae_val, dtype=np.float64)
        np.fill_diagonal(pae, 0.5)
        n_ch = len(cx.all_chains)
        cp = np.full((n_ch, n_ch), 0.12, dtype=np.float64)
        if n_ch >= 2:
            cp[0, 1] = cp[1, 0] = max(0.05, iptm_b - 0.08)
            for j in range(2, n_ch):
                cp[1, j] = cp[j, 1] = iptm_b
        summary = {
            "iptm": iptm_b,
            "ptm": 0.78,
            "ranking_score": iptm_b,
            "chain_iptm": [0.40, iptm_b] + [iptm_b] * max(0, n_ch - 2),
            "chain_pair_iptm": cp.tolist(),
        }
        conf = {
            "pae": pae.tolist(),
            "token_chain_ids": token_chains,
            "atom_chain_ids": atom_chains,
            "atom_plddts": atom_plddts,
        }
        (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
        (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
        return cif_path, summary, conf


def _make_mock_wave7_master_99aa(path: pathlib.Path, seq_a: str, seq_b: str) -> None:
    rows = [
        {"design_id": "p2_hybsol1_7A_lmpnn_c1_direct", "source_backbone": "w2a_bb02", "sequence": seq_a, "holo_struct": ""},
        {"design_id": "p2_hybsol1_7B_carb_c1_direct", "source_backbone": "w2a_bb02", "sequence": seq_b, "holo_struct": ""},
    ]
    gb.write_tsv(path, rows)


class TestN624GlycoWave9(unittest.TestCase):
    def test_load_real_parents_and_single_mutant_rules(self) -> None:
        """Verify real Wave 7 parents and hard single-mutant rules (no W, no 92->Y, no 84->N, pos47 fixed, 0/0/0, hp<=5)."""
        real_w7 = REPO_ROOT / "glyco_binders" / "results" / "wave7_arm2_a3g3f_hall" / "wave7_master.tsv"
        if real_w7.exists():
            parents = w9.load_wave9_parents(real_w7)
            self.assertEqual(set(parents), {"H1_7A", "H1_7B"})
            for pid, pinfo in parents.items():
                seq = pinfo["sequence"]
                self.assertEqual(len(seq), 99)
                self.assertEqual(seq[46], "G")
                self.assertEqual(proposals.cp_count(seq), 0)
                self.assertEqual(proposals.sequon_count(seq), 0)

            singles = w9.generate_wave9_single_mutants(parents)
            ids = [r["design_id"] for r in singles]
            self.assertIn("H1_7A_wt", ids)
            self.assertIn("H1_7B_wt", ids)
            for r in singles:
                self.assertEqual(r["target_glycoform"], "A3G3F")
                self.assertEqual(proposals.cp_count(r["sequence"]), 0)
                self.assertEqual(proposals.sequon_count(r["sequence"]), 0)
                self.assertLessEqual(int(r["max_hydropatch"]), 5)
                if r["is_control"] == 0:
                    pos = int(r["mut_pos"])
                    p_seq = parents[r["parent_id"]]["sequence"]
                    mut_aa = r["sequence"][pos - 1]
                    self.assertNotEqual(mut_aa, p_seq[pos - 1])
                    self.assertNotEqual(pos, 47)
                    self.assertNotEqual(mut_aa, "W")
                    if pos == 92:
                        self.assertNotEqual(mut_aa, "Y")
                    if pos == 84:
                        self.assertNotEqual(mut_aa, "N")

        # Explicit negative tests for forbidden mutations and hydropatch > 5
        fake_seq = ("TVTKSGSNGGSATLSVSASTVKEGETLTLQLTTNYGGTLTATWYFKGEEVKKETIGGGGSATLVIENAKTSDSGTYTVVLQSVDGSVVYTLSVTVTVVE")
        self.assertEqual(len(fake_seq), 99)
        fake_parents = {
            "H1_7A": {"parent_id": "H1_7A", "source_design_id": "d1", "source_backbone": "w2a_bb02", "sequence": fake_seq},
            "H1_7B": {"parent_id": "H1_7B", "source_design_id": "d2", "source_backbone": "w2a_bb02", "sequence": fake_seq},
        }
        bad_table = {
            "H1_7A": {
                47: ("A", "D"),       # pos 47 fixed -> MUST reject all
                92: ("Y", "W", "D"),  # 92->Y & W -> MUST reject, allow D
                84: ("N", "C", "P", "E"),  # 84->N, C, P -> MUST reject, allow E
                75: ("S", "V", "I"),  # 75 is A -> pos 75->S clean; check identity A skipped
            },
            "H1_7B": {},
        }
        res = w9.generate_wave9_single_mutants(fake_parents, mutation_tables=bad_table)
        non_wt = [r for r in res if r["is_control"] == 0]
        muts = [r["mutations"] for r in non_wt]
        self.assertNotIn("G47A", muts)
        self.assertNotIn("G47D", muts)
        self.assertNotIn("S92Y", muts)
        self.assertNotIn("S92W", muts)
        self.assertNotIn("D84N", muts)
        self.assertNotIn("D84C", muts)
        self.assertNotIn("D84P", muts)
        self.assertIn("S92D", muts)
        self.assertIn("D84E", muts)

        # Hydropatch > 5 rejection
        hp_seq = list(fake_seq)
        hp_seq[10:15] = list("LLLLL")  # 5-mer hydrophobic patch -> adding 6th L at pos 16 creates 6-mer (>5)
        hp_parents = {
            "H1_7A": {"parent_id": "H1_7A", "source_design_id": "d1", "source_backbone": "w2a_bb02", "sequence": "".join(hp_seq)},
            "H1_7B": {"parent_id": "H1_7B", "source_design_id": "d2", "source_backbone": "w2a_bb02", "sequence": fake_seq},
        }
        res_hp = w9.generate_wave9_single_mutants(hp_parents, mutation_tables={"H1_7A": {16: ("L", "D")}, "H1_7B": {}})
        muts_hp = [r["mutations"] for r in res_hp if r["is_control"] == 0]
        self.assertEqual(muts_hp, [f"{hp_seq[15]}16D"])

    def test_stage1_shortlist_and_stage2_combo_bare_guard(self) -> None:
        """Verify Stage-1 bare shortlist cap (28 + 2 WT) and Stage-2 bare<=0.22 guard + pos dedup."""
        p_seq = "TVTKSGSNGGSATLSVSASTVKEGETLTLQLTTNYGGTLTATWYFKGEEVKKETIGGGGSATLVIENAKTSDSGTYTVVLQSVDGSVVYTLSVTVTVVE"
        s1_rows: list[dict[str, Any]] = [
            {
                "design_id": "H1_7A_wt", "parent_id": "H1_7A", "is_control": 1, "mut_pos": 0, "mutations": "WT",
                "sequence": p_seq, "arm2_a3g3f_ipTM": 0.69, "arm2_bare_ipTM": 0.13, "arm2_ctld_contacts": 0,
                "decoy_n523_iptm": 0.37, "glyco_ipSAE_total": 0.22, "max_hydropatch": 3,
            },
            {
                "design_id": "H1_7B_wt", "parent_id": "H1_7B", "is_control": 1, "mut_pos": 0, "mutations": "WT",
                "sequence": p_seq, "arm2_a3g3f_ipTM": 0.66, "arm2_bare_ipTM": 0.10, "arm2_ctld_contacts": 0,
                "decoy_n523_iptm": 0.39, "glyco_ipSAE_total": 0.20, "max_hydropatch": 3,
            },
        ]
        # Add 32 passing non-controls to verify cap=28 (+2 controls = 30)
        # Also test bare>0.22 guard in Stage 2: pos 5 has bare=0.25 (best N523=0.10) -> MUST be excluded from Stage 2 combos!
        test_specs = [
            (5, "K", 0.72, 0.25, 0.10, 0.30),   # bare > 0.22 -> MUST be excluded from combos!
            (75, "D", 0.70, 0.15, 0.20, 0.25),
            (75, "E", 0.68, 0.15, 0.24, 0.22),  # same pos 75, worse N523 -> dedup keeps 75D!
            (77, "K", 0.71, 0.16, 0.21, 0.28),
            (82, "R", 0.69, 0.14, 0.22, 0.29),
            (90, "E", 0.67, 0.18, 0.23, 0.24),
            (92, "D", 0.66, 0.17, 0.25, 0.26),
            (88, "Q", 0.65, 0.19, 0.26, 0.24),
            (71, "D", 0.64, 0.15, 0.27, 0.23),  # 7th valid pos -> capped at top 6 positions!
        ]
        for pos, aa, a3, bare, n523, ips in test_specs:
            chars = list(p_seq)
            chars[pos - 1] = aa
            s1_rows.append(
                {
                    "design_id": f"H1_7A_{p_seq[pos-1]}{pos}{aa}",
                    "parent_id": "H1_7A",
                    "is_control": 0,
                    "mut_pos": pos,
                    "mutations": f"{p_seq[pos-1]}{pos}{aa}",
                    "sequence": "".join(chars),
                    "arm2_a3g3f_ipTM": a3,
                    "arm2_bare_ipTM": bare,
                    "arm2_ctld_contacts": 0,
                    "decoy_n523_iptm": n523,
                    "glyco_ipSAE_total": ips,
                    "max_hydropatch": 3,
                }
            )
        # Pad more passing rows so shortlist cap=28 is exercised
        for idx, pos in enumerate([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34]):
            chars = list(p_seq)
            chars[pos - 1] = "D" if chars[pos - 1] != "D" else "E"
            s1_rows.append(
                {
                    "design_id": f"H1_7A_pad{idx}",
                    "parent_id": "H1_7A",
                    "is_control": 0,
                    "mut_pos": pos,
                    "mutations": f"{p_seq[pos-1]}{pos}{chars[pos-1]}",
                    "sequence": "".join(chars),
                    "arm2_a3g3f_ipTM": 0.61,
                    "arm2_bare_ipTM": 0.30,
                    "arm2_ctld_contacts": 0,
                    "decoy_n523_iptm": 0.34,
                    "glyco_ipSAE_total": 0.21,
                    "max_hydropatch": 3,
                }
            )

        short = w9.select_stage1_bare_shortlist(s1_rows, max_noncontrol=28)
        self.assertEqual(len(short), 30)  # 2 WT controls + 28 non-controls
        self.assertEqual(sum(int(r["is_control"]) for r in short), 2)

        combos = w9.build_wave9_combo_mutants(s1_rows)
        self.assertGreater(len(combos), 0)
        self.assertLessEqual(len(combos), 12)
        for c in combos:
            self.assertEqual(c["target_glycoform"], "A3G3F")
            pos_list = [int(x) for x in str(c["mut_pos"]).split(",")]
            self.assertNotIn(5, pos_list)   # bare=0.25 > 0.22 excluded
            self.assertNotIn(71, pos_list)  # 7th pos excluded by top-6 cap
            self.assertNotIn("E", [m[-1] for m in c["mutations"].split("+") if "75" in m])  # 75D kept over 75E
            self.assertIn(int(c["n_mutations"]), (2, 3))
        self.assertTrue(any(int(c["n_mutations"]) == 3 for c in combos))
        self.assertTrue(any(int(c["n_mutations"]) == 2 for c in combos))

        # Verify select_wave9_finalists enforces target_glycoform == "A3G3F" even when missing in input rows
        for r in s1_rows:
            r["delta_vs_bare"] = float(r["arm2_a3g3f_ipTM"]) - float(r["arm2_bare_ipTM"])
        fins = w9.select_wave9_finalists(s1_rows, [], max_finalists=8)
        self.assertGreater(len(fins), 0)
        self.assertTrue(all(f["target_glycoform"] == "A3G3F" for f in fins))

    def test_pucker_aware_seed_picker(self) -> None:
        """Verify select_pucker_ok_seed_cifs picks first seed with ring_pucker_ok==1 and stages tmol inputs."""
        with tempfile.TemporaryDirectory() as td:
            s3 = pathlib.Path(td) / "stage3"
            b_seq = ("WYKQDEGRSTQ" * 7)[:68]
            did = "H1_7A_S75D"
            did_lo = did.lower()

            # Build seed 1 with invalid ring pucker (corrupt C1/O5 coordinates of sugar chain C)
            s1_a3 = s3 / "af3_a3g3f_s1_out" / did_lo
            s1_b = s3 / "af3_bare_s1_out" / f"{did_lo}_bare"
            s1_a3.mkdir(parents=True)
            s1_b.mkdir(parents=True)
            cif_bad = s1_a3 / f"{did_lo}_model.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(cif_bad, binder_seq=b_seq, binder_mode="good")
            # Flatten HETATM z-coords on chain C to force invalid Cremer-Pople pucker
            bad_lines = []
            for ln in cif_bad.read_text(encoding="utf-8").splitlines():
                if ln.startswith("HETATM"):
                    parts = ln.split()
                    if parts[6] == "C":
                        parts[12] = "0.000"
                        ln = " ".join(parts)
                bad_lines.append(ln)
            cif_bad.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
            (s1_a3 / f"{did_lo}_summary_confidences.json").write_text("{}", encoding="utf-8")
            (s1_a3 / f"{did_lo}_confidences.json").write_text("{}", encoding="utf-8")
            (s1_b / f"{did_lo}_bare_model.cif").write_text("data_b\n", encoding="utf-8")
            (s1_b / f"{did_lo}_bare_summary_confidences.json").write_text("{}", encoding="utf-8")
            (s1_b / f"{did_lo}_bare_confidences.json").write_text("{}", encoding="utf-8")

            # Build seed 2 with valid chair pucker (ring_pucker_ok==1)
            s2_a3 = s3 / "af3_a3g3f_s2_out" / f"{did_lo}_s2"
            s2_b = s3 / "af3_bare_s2_out" / f"{did_lo}_bare_s2"
            s2_a3.mkdir(parents=True)
            s2_b.mkdir(parents=True)
            tw6._make_synthetic_arm2_a3g3f_chair_cif(s2_a3 / f"{did_lo}_s2_model.cif", binder_seq=b_seq, binder_mode="good")
            (s2_a3 / f"{did_lo}_s2_summary_confidences.json").write_text("{}", encoding="utf-8")
            (s2_a3 / f"{did_lo}_s2_confidences.json").write_text("{}", encoding="utf-8")
            (s2_b / f"{did_lo}_bare_s2_model.cif").write_text("data_b2\n", encoding="utf-8")
            (s2_b / f"{did_lo}_bare_s2_summary_confidences.json").write_text("{}", encoding="utf-8")
            (s2_b / f"{did_lo}_bare_s2_confidences.json").write_text("{}", encoding="utf-8")

            sel = w9.select_pucker_ok_seed_cifs([{"design_id": did}], s3)
            self.assertEqual(len(sel), 1)
            self.assertEqual(sel[0]["tmol_seed_used"], 2)
            self.assertEqual(sel[0]["best_seed_ring_pucker_ok"], 1)
            self.assertTrue((s3 / "tmol_in_a3g3f" / did_lo / f"{did_lo}_model.cif").exists())
            self.assertTrue((s3 / "tmol_in_bare" / f"{did_lo}_bare" / f"{did_lo}_bare_model.cif").exists())

    def test_end_to_end_wave9_and_go_nogo_gates(self) -> None:
        """End-to-end Stage 1 -> Stage 2 -> Stage 3 (3-seed A3G3F/bare/N523, pucker tmol, SC fallback, clash, GO/NO-GO)."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            out_dir = root / "w9"
            (run / "targets").mkdir(parents=True)

            # Build synthetic CIF matching arm2 sequence + full_bare CIF
            seq_a = "TVTKSGSNGGSATLSVSASTVKEGETLTLQLTTNYGGTLTATWYFKGEEVKKETIGGGGSATLVIENAKTSDSGTYTVVLQSVDGSVVYTLSVTVTVVE"
            seq_b = "TVTKSGSNGGAATLSVSASTVKQGETLTLTLTTNYGGTLTATWYFKGDEVKKETIGGGGSSTLTIENAKVEDSGTYTVVLTSVSGSVVYTLSVTVTVVQ"
            ref_cif = root / "ref_arm2.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(ref_cif, binder_seq=seq_a, binder_mode="good", start_res=1, end_res=215)
            arm2_seq = tw8._arm2_seq_matching_cif(ref_cif)
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            full_fc = ["A"] * 994
            full_fc[436 - 26 : 436 - 26 + 215] = list(arm2_seq)
            full_fc[523 - 26] = "N"
            full_fc[767 - 26] = "N"
            full_str = "".join(full_fc)
            msa_json = root / "msa_full_data.json"
            msa_json.write_text(
                json.dumps(
                    {
                        "sequences": [
                            {
                                "protein": {
                                    "id": "A",
                                    "sequence": full_str,
                                    "unpairedMsa": f">fc\n{full_str}\n",
                                    "pairedMsa": "",
                                    "templates": [],
                                }
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            full_bare_cif = root / "full_bare.cif"
            tw8._write_synthetic_full_bare_cif(full_bare_cif, ref_cif, s4_start_res=488)

            w7_tsv = root / "wave7_master.tsv"
            _make_mock_wave7_master_99aa(w7_tsv, seq_a, seq_b)

            # Use a compact mutation table in Stage 1 so e2e test runs in seconds while exercising all stages
            compact_table = {
                "H1_7A": {
                    75: ("D", "E"),
                    77: ("K",),
                    92: ("D",),
                    90: ("E",),
                },
                "H1_7B": {
                    82: ("D",),
                    84: ("E",),
                    92: ("Q",),
                },
            }
            mock_runner = _Wave9MockAF3Runner()
            with unittest.mock.patch.dict(w9.WAVE9_MUTATION_TABLES, compact_table, clear=True):
                s1_res = w9.run_stage1_single_scan(
                    run=run,
                    out_dir=out_dir,
                    wave7_master_tsv=w7_tsv,
                    msa_json=msa_json,
                    max_bare_noncontrol=28,
                    jax_cache_dir=str(root / "jax"),
                    runner=mock_runner,
                )
            self.assertEqual(s1_res["n_variants"], 10)  # 2 WT + 8 singles
            self.assertGreaterEqual(s1_res["n_shortlisted_bare"], 2)

            # Stage 2: combos
            s2_res = w9.run_stage2_combo_scan(
                run=run,
                out_dir=out_dir,
                msa_json=msa_json,
                jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertGreater(s2_res["n_combos"], 0)

            # Stage 3 prep + AF3 + ReGlyco + tmol prep + report
            rc_3p = w9.cmd_stage3_finalists_prep(
                argparse.Namespace(
                    run=str(run), out_dir=str(out_dir), arm2_fasta="", n523_fasta="", n767_fasta="", msa_json=str(msa_json), max_finalists=8
                )
            )
            self.assertEqual(rc_3p, 0)
            s3_dir = out_dir / "stage3"
            finalists = gb.read_tsv(s3_dir / "stage3_finalists.tsv")
            self.assertGreaterEqual(len(finalists), 1)
            self.assertLessEqual(len(finalists), 8)
            self.assertTrue(all(r["target_glycoform"] == "A3G3F" for r in finalists))

            c3 = w9.run_stage3_af3(s3_dir, runner=mock_runner)
            self.assertEqual(c3["n523_s2"], len(finalists))
            self.assertEqual(c3["n523_s3"], len(finalists))
            self.assertEqual(c3["a4g2f"], len(finalists))
            self.assertEqual(c3["n767"], len(finalists))
            self.assertEqual(c3["histag"], 2 * len(finalists))

            w9.cmd_stage3_prep_reglyco(argparse.Namespace(out_dir=str(out_dir)))
            rg_out = s3_dir / "reglyco_out"
            rg_out.mkdir(parents=True, exist_ok=True)
            gb.write_tsv(
                rg_out / "scores.tsv",
                [
                    {
                        "complex": r["design_id"],
                        "glycan": "A3G3F",
                        "clash_frac_17": "0.0900",
                        "median_mind": "2.4000",
                        "block_score": "0.7500",
                    }
                    for r in finalists
                ],
            )
            w9.cmd_stage3_prep_tmol(argparse.Namespace(out_dir=str(out_dir)))
            gb.write_tsv(s3_dir / "tmol_scored.tsv", [], ["design_id", "sc_python"])

            w9.cmd_stage3_report(
                argparse.Namespace(
                    out_dir=str(out_dir),
                    run=str(run),
                    arm2_fasta="",
                    full_bare_cif=str(full_bare_cif),
                )
            )
            master = gb.read_tsv(out_dir / "wave9_master.tsv")
            self.assertGreaterEqual(len(master), 9)
            fin0_m = next(r for r in master if r["design_id"] == finalists[0]["design_id"])
            self.assertEqual(fin0_m["is_finalist"], "1")
            self.assertEqual(fin0_m["all_3seeds_ctld_zero"], "1")
            self.assertNotEqual(fin0_m["decoy_n523_iptm_s1"], "")
            self.assertNotEqual(fin0_m["decoy_n523_iptm_s2"], "")
            self.assertNotEqual(fin0_m["decoy_n523_iptm_s3"], "")
            self.assertNotEqual(fin0_m["decoy_n523_iptm_mean"], "")
            self.assertNotEqual(fin0_m["decoy_n523_iptm_max"], "")
            self.assertEqual(fin0_m["best_seed_ring_pucker_ok"], "1")
            self.assertEqual(fin0_m["sc_source"], "af3_unrelaxed")
            self.assertEqual(fin0_m["full_enzyme_clash_ok"], "1")
            self.assertEqual(fin0_m["full_enzyme_s4_start_res"], "488")
            self.assertNotEqual(fin0_m["arm2_a4g2f_ipTM"], "")

            # Verify Tier-1 and Tier-2 GO/NO-GO gates
            pass_row = {
                "sequence": seq_a,
                "arm2_a3g3f_ipTM_mean": 0.65,
                "all_3seeds_ctld_zero": 1,
                "delta_vs_bare_3seed_mean": 0.45,
                "glyco_ipSAE_total_3seed_mean": 0.28,
                "decoy_n523_iptm_mean": 0.26,
                "decoy_n767_iptm": 0.22,
                "reglyco_pass": 1,
                "sc_python": 0.68,
                "histag_pass": 1,
                "full_enzyme_clash_ok": 1,
                "best_seed_ring_pucker_ok": 1,
            }
            ev1 = w9.evaluate_wave9_go_nogo(pass_row)
            self.assertEqual(ev1["go_nogo_pass"], 1)
            self.assertEqual(ev1["wave9_tier2_pass"], 1)

            t2_row = dict(
                pass_row,
                arm2_a3g3f_ipTM_mean=0.57,
                delta_vs_bare_3seed_mean=0.28,
                glyco_ipSAE_total_3seed_mean=0.18,
                decoy_n523_iptm_mean=0.33,
                decoy_n767_iptm=0.32,
                sc_python=0.52,
                best_seed_ring_pucker_ok=0,
            )
            ev2 = w9.evaluate_wave9_go_nogo(t2_row)
            self.assertEqual(ev2["go_nogo_pass"], 0)
            self.assertEqual(ev2["wave9_tier2_pass"], 1)

            self.assertTrue((out_dir / "stage_summary.tsv").exists())
            w9_sum = json.loads((out_dir / "wave9_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(w9_sum["status"], "COMPLETE")

    def test_cli_and_shell_runner_gate(self) -> None:
        """Verify Wave 9 CLI subcommands, --seed precedence, bash -n, and check_stage_runner."""
        parser = w9.build_parser()
        runner_sh = DESIGN_DIR / "run_n624_glyco_wave9.sh"
        runner_txt = runner_sh.read_text(encoding="utf-8")

        invocations = [
            ("stage1_single_scan", ["stage1_single_scan", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
            ("stage2_combo_scan", ["stage2_combo_scan", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
            ("stage3_finalists_prep", ["stage3_finalists_prep", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
            ("stage3_af3", ["stage3_af3", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
            ("stage3_prep_reglyco", ["stage3_prep_reglyco", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
            ("stage3_prep_tmol", ["stage3_prep_tmol", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
            ("stage3_report", ["stage3_report", "--out-dir", "<DATA_ROOT>/pd/runs/r/w9"]),
        ]
        for subcmd, argv in invocations:
            self.assertIn(subcmd, runner_txt)
            ns = parser.parse_args(argv)
            self.assertEqual(ns.cmd, subcmd)
            self.assertEqual(ns.seed, 0)
            self.assertEqual(parser.parse_args(["--seed", "7", *argv]).seed, 7)
            self.assertEqual(parser.parse_args([*argv, "--seed", "7"]).seed, 7)

        r_bn = subprocess.run(["bash", "-n", str(runner_sh)], capture_output=True, text=True)
        self.assertEqual(r_bn.returncode, 0, r_bn.stderr)
        checker = REPO_ROOT / "agents" / "neon-coder" / "tools" / "check_stage_runner.py"
        r_chk = subprocess.run([sys.executable, str(checker), str(runner_sh)], capture_output=True, text=True)
        self.assertEqual(r_chk.returncode, 0, r_chk.stdout + r_chk.stderr)
        self.assertIn("ALLOW_COEXIST_MD", runner_txt)
        self.assertNotIn(" /tmp/", runner_txt)

    def test_wave9_dual_n523_n624_competition(self) -> None:
        """Offline test for intact arm2 N523-only vs dual N523+N624 competition assay."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            out_dir = root / "dual_comp"
            (run / "targets").mkdir(parents=True)

            # Build 215-aa arm2 with N523 sequon at 88..90 (NLT) and N624 sequon at 189..191 (NGT)
            arr = list("G" * 215)
            arr[87:90] = list("NLT")
            arr[185:191] = list("CTTNGT")
            arm2_seq = "".join(arr)
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            self.assertEqual(w9dc.find_n523_pos_in_arm2(arm2_seq), 88)

            real_w9 = REPO_ROOT / "glyco_binders" / "results" / "wave9_rational_n523_counter" / "wave9_master.tsv"
            if real_w9.exists():
                top5 = w9dc.load_top5_wave9_designs(real_w9)
                self.assertEqual([r["design_id"] for r in top5], list(w9dc.TOP5_WAVE9_DESIGNS))
                w9_tsv = real_w9
            else:
                w9_tsv = root / "wave9_master.tsv"
                base_seq = "TVTKSGSNGGSATLSVSASTVKEGETLTLQLTTNYGGTLTATWYFKGEEVKKETIGGGGSATLVIENAKTSDSGTYTVVLQSVDGSVVYTLSVTVTVVE"
                gb.write_tsv(
                    w9_tsv,
                    [
                        {
                            "design_id": did,
                            "sequence": base_seq,
                            "arm2_a3g3f_ipTM_mean": "0.6800",
                            "decoy_n523_iptm_mean": "0.3700",
                            "delta_vs_bare_3seed_mean": "0.5500",
                        }
                        for did in w9dc.TOP5_WAVE9_DESIGNS
                    ],
                )

            # Check JSON builders (C..N for N523-only; C..N + O..Z for dual)
            j_n5 = w9dc.build_arm2_n523_only_json(
                name="t_n5", arm2_seq=arm2_seq, n523_pos=88, binder_seq="ADEFGHIK" * 8, seed=1
            )
            ligs_n5 = [e["ligand"]["id"] for e in j_n5["sequences"] if "ligand" in e]
            self.assertEqual(ligs_n5, [chr(c) for c in range(ord("C"), ord("N") + 1)])
            self.assertIn([["A", 88, "ND2"], ["C", 1, "C1"]], j_n5["bondedAtomPairs"])

            j_dual = w9dc.build_arm2_dual_n523_n624_json(
                name="t_dual", arm2_seq=arm2_seq, n523_pos=88, binder_seq="ADEFGHIK" * 8, seed=2
            )
            ligs_dual = [e["ligand"]["id"] for e in j_dual["sequences"] if "ligand" in e]
            self.assertEqual(ligs_dual, [chr(c) for c in range(ord("C"), ord("Z") + 1)])
            self.assertIn([["A", 88, "ND2"], ["C", 1, "C1"]], j_dual["bondedAtomPairs"])
            self.assertIn([["A", 189, "ND2"], ["O", 1, "C1"]], j_dual["bondedAtomPairs"])

            class _DualMockRunner:
                def __init__(self) -> None:
                    self.calls: list[dict[str, Any]] = []

                def predict_json(self, payload: dict[str, Any], out_d: pathlib.Path, job_name: str):
                    self.calls.append(payload)
                    out_d.mkdir(parents=True, exist_ok=True)
                    prots = [e["protein"] for e in payload["sequences"] if "protein" in e]
                    ligs = [e["ligand"] for e in payload["sequences"] if "ligand" in e]
                    b_seq = prots[1]["sequence"]
                    cif_p = out_d / f"{job_name}_model.cif"
                    is_dual = len(ligs) == 24
                    tw6._make_synthetic_arm2_a3g3f_chair_cif(
                        cif_p,
                        binder_seq=b_seq,
                        binder_mode="good" if is_dual else "far",
                        start_res=1,
                        end_res=215,
                    )
                    if is_dual:
                        # Remap existing C..N (N624 sugars near binder) to O..Z, and add C..N (N523) far at (-60, 0, 0)
                        c_to_o = {chr(ord("C") + i): chr(ord("O") + i) for i in range(12)}
                        lines_out: list[str] = []
                        n523_het: list[str] = []
                        for ln in cif_p.read_text(encoding="utf-8").splitlines():
                            if ln.startswith("HETATM"):
                                parts = ln.split()
                                old_ch = parts[6]
                                new_ch = c_to_o[old_ch]
                                parts_oz = list(parts)
                                parts_oz[6] = new_ch
                                parts_oz[16] = new_ch
                                lines_out.append(" ".join(parts_oz))
                                parts_cn = list(parts)
                                parts_cn[10] = "-60.000"
                                parts_cn[11] = "0.000"
                                parts_cn[12] = "0.000"
                                n523_het.append(" ".join(parts_cn))
                            elif ln.strip() == "#" and n523_het:
                                lines_out.extend(n523_het)
                                n523_het = []
                                lines_out.append(ln)
                            else:
                                lines_out.append(ln)
                        if n523_het:
                            lines_out.extend(n523_het)
                        cif_p.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

                    iptm_b = 0.72 if is_dual else 0.16
                    n_ch = 2 + len(ligs)
                    summary = {
                        "iptm": iptm_b,
                        "ptm": 0.78,
                        "chain_iptm": [0.40, iptm_b] + [iptm_b] * len(ligs),
                        "chain_pair_iptm": [[0.1] * n_ch for _ in range(n_ch)],
                    }
                    conf = {"atom_plddts": [87.0]}
                    (out_d / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
                    (out_d / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
                    return cif_p, summary, conf

            mock_r = _DualMockRunner()
            res = w9dc.run_dual_competition(
                run=run,
                out_dir=out_dir,
                wave9_master_tsv=w9_tsv,
                msa_json=None,
                seeds=(1, 2, 3),
                runner=mock_r,
            )
            self.assertEqual(len(mock_r.calls), 30)  # 5 designs x 3 seeds x 2 assays
            self.assertEqual(res["n_designs"], 5)
            self.assertEqual(res["n_n624_dominant"], 5)
            self.assertEqual(res["n_3of3_n624_wins"], 5)

            tsv_rows = gb.read_tsv(out_dir / "wave9_dual_n523_n624_competition.tsv")
            self.assertEqual(len(tsv_rows), 5)
            for row in tsv_rows:
                self.assertEqual(row["n624_win_rate"], "3/3")
                self.assertEqual(row["dual_dominant_site"], "N624")
                self.assertEqual(row["dual_arm2_ctld_c45_max"], "0")
                self.assertGreaterEqual(float(row["dual_n624_glycan_c45_mean"]), 15.0)
                self.assertEqual(float(row["dual_n523_glycan_c45_mean"]), 0.0)
                self.assertAlmostEqual(float(row["n523_only_iptm_mean"]), 0.16, places=3)


if __name__ == "__main__":
    unittest.main()
