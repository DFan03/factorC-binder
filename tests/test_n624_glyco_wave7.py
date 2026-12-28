#!/usr/bin/env python3
"""Offline unit tests for Wave 7 (`n624_glyco_wave7.py` + `run_n624_glyco_wave7.sh`)."""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
TESTS_DIR = REPO_ROOT / "tests"
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_wave7 as w7  # noqa: E402
import test_n624_glyco_wave6 as tw6  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402


class _Wave7MockAF3Runner:
    """Deterministic offline AF3 mock for 215-aa arm2, N523/N767 A3G3F decoys, monomer, and His6."""

    def __init__(
        self,
        *,
        all_dead: bool = False,
        iptm_by_seq: dict[str, float] | None = None,
        bare_iptm_by_seq: dict[str, float] | None = None,
        mode_by_seq: dict[str, str] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.all_dead = all_dead
        self.iptm_by_seq = dict(iptm_by_seq or {})
        self.bare_iptm_by_seq = dict(bare_iptm_by_seq or {})
        self.mode_by_seq = dict(mode_by_seq or {})

    def predict_json(
        self, payload: dict[str, Any], out_dir: pathlib.Path, job_name: str
    ) -> tuple[pathlib.Path, dict[str, Any], dict[str, Any]]:
        self.calls.append(payload)
        out_dir.mkdir(parents=True, exist_ok=True)
        seqs = payload["sequences"]
        prots = [e["protein"] for e in seqs if "protein" in e]
        ligs = [e["ligand"] for e in seqs if "ligand" in e]
        is_glyco = len(ligs) > 0
        cif_path = out_dir / f"{job_name}_model.cif"

        if len(prots) == 1:
            # Monomer prediction (chain A = binder)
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
        b_mode = self.mode_by_seq.get(b_seq, "far" if self.all_dead else "good")

        if t_len == 215:
            tw6._make_synthetic_arm2_a3g3f_chair_cif(
                cif_path,
                binder_seq=b_seq,
                binder_mode=b_mode,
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
        else:
            # Decoy N523 / N767 (101 aa) + 12-sugar A3G3F -> binder far (low off-target ipTM)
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

        if t_len != 215:
            iptm_b = 0.16
            pae_val = 19.0
        elif not is_glyco:
            iptm_b = self.bare_iptm_by_seq.get(b_seq, 0.18)
            pae_val = 15.0
        elif self.all_dead:
            iptm_b = 0.08
            pae_val = 22.0
        elif len(ligs) == 7:
            iptm_b = 0.44
            pae_val = 9.0
        elif len(ligs) == 9:
            iptm_b = 0.60
            pae_val = 5.0
        else:
            # Reward W/Y/Q substitutions slightly so MCMC improves cleanly
            wy_bonus = min(0.10, 0.008 * (b_seq.count("W") + b_seq.count("Y")))
            iptm_b = self.iptm_by_seq.get(b_seq, min(0.88, 0.66 + wy_bonus))
            pae_val = 3.2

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


def _make_mock_wave4_master(path: pathlib.Path, seqs: dict[str, str], ref_cif: pathlib.Path | None = None) -> None:
    rows = []
    for short_id, full_id, _ in w7.W2A_SEED_SPECS:
        seq = seqs[short_id]
        rows.append(
            {
                "design_id": full_id,
                "source_backbone": "w2a_bb02",
                "sequence": seq,
                "holo_struct": str(ref_cif) if ref_cif is not None else "",
            }
        )
    gb.write_tsv(path, rows)


class TestN624GlycoWave7(unittest.TestCase):
    def test_load_real_wave4_w2a_seeds_and_stage0_baseline_selection_and_abort(self) -> None:
        """Extract all 4 real w2a_bb02 seeds (0 C/P/sequon), test Stage-0 ranking tie-break & biological abort."""
        real_w4 = REPO_ROOT / "glyco_binders" / "results" / "wave4_arm2_rfd4" / "wave4_master.tsv"
        if real_w4.exists():
            real_seeds = w7.load_w2a_seed_candidates(real_w4)
            self.assertEqual(len(real_seeds), 4)
            self.assertEqual([s["seed_id"] for s in real_seeds], ["p1_lmpnn4", "p2_hybsol2", "p2_hybsol3", "p2_hybsol1"])
            for s in real_seeds:
                self.assertEqual(s["cys_cnt"], 0)
                self.assertEqual(s["pro_cnt"], 0)
                self.assertEqual(s["sequon_cnt"], 0)
                self.assertEqual(proposals.cp_count(s["sequence"]), 0)
                self.assertEqual(proposals.sequon_count(s["sequence"]), 0)
                self.assertGreaterEqual(len(s["sequence"]), 80)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            (run / "targets").mkdir(parents=True)
            arm2_seq = tw6._make_arm2_seq()
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            seqs = {
                "p1_lmpnn4": ("WYKQDEGRSTQ" * 7)[:68],
                "p2_hybsol2": ("EYKQDEGRSTQ" * 7)[:68],
                "p2_hybsol3": ("DYKQDEGRSTQ" * 7)[:68],
                "p2_hybsol1": ("KYKQDEGRSTQ" * 7)[:68],
            }
            w4_tsv = root / "wave4_master.tsv"
            _make_mock_wave4_master(w4_tsv, seqs)

            # Case A: Biological abort ONLY when all 4 have ipTM < 0.15 AND c45 < 10
            out_abort = root / "w7_abort"
            sum_abort = w7.run_stage0_arm2_baseline(
                run=run,
                out_dir=out_abort,
                wave4_master_tsv=w4_tsv,
                msa_json=None,
                runner=_Wave7MockAF3Runner(all_dead=True),
            )
            self.assertEqual(sum_abort["status"], "BIOLOGICAL_ABORT")
            self.assertTrue((out_abort / ".done_stage0_abort").exists())
            self.assertTrue((out_abort / "stage0_w2a_a3g3f_baseline.tsv").exists())

            # Case B: Tie-break favors p1_lmpnn4 + p2_hybsol2 when deltas are close,
            # while clearly rejecting CTLD-clashing candidate even with higher raw ipTM.
            out_ok = root / "w7_ok"
            runner_ok = _Wave7MockAF3Runner(
                iptm_by_seq={
                    seqs["p1_lmpnn4"]: 0.72,
                    seqs["p2_hybsol2"]: 0.72,
                    seqs["p2_hybsol3"]: 0.72,  # tied with p1_lmpnn4 & p2_hybsol2 -> tie-break prefers p1+p2_2
                    seqs["p2_hybsol1"]: 0.85,  # clashes CTLD -> must NOT outrank CTLD-clean seeds!
                },
                bare_iptm_by_seq={s: 0.15 for s in seqs.values()},
                mode_by_seq={seqs["p2_hybsol1"]: "ctld_clash"},
            )
            sum_ok = w7.run_stage0_arm2_baseline(
                run=run,
                out_dir=out_ok,
                wave4_master_tsv=w4_tsv,
                msa_json=None,
                runner=runner_ok,
            )
            self.assertEqual(sum_ok["status"], "OK")
            self.assertFalse((out_ok / ".done_stage0_abort").exists())
            self.assertEqual(sum_ok["selected_seed_ids"], ["p1_lmpnn4", "p2_hybsol2"])
            seeds_rows = gb.read_tsv(out_ok / "stage0_seeds.tsv")
            self.assertEqual(len(seeds_rows), 2)
            self.assertTrue(all(int(r["arm2_ctld_contacts"]) == 0 for r in seeds_rows))

    def test_wave7_stage1_arm_configs_and_checkpoint_harvest_rules(self) -> None:
        """Verify exact Platinum Stage-1 weights/scopes and strict hamming>=4 + bare_evaluated + ctld==0 harvest."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            arm2_fa = root / "arm2.fasta"
            arm2_fa.write_text(f">arm2\n{tw6._make_arm2_seq()}\n", encoding="utf-8")
            ref_cif = root / "ref_arm2.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(ref_cif, binder_seq="ADEFGHIK" * 8, start_res=1, end_res=215)

            cfgs = w7.build_wave7_stage1_arm_configs(
                {
                    "seed_id": "p1_lmpnn4",
                    "source_backbone": "w2a_bb02",
                    "sequence": "ADEFGHIK" * 8,
                    "ref_cif": str(ref_cif),
                },
                stage1_dir=root / "stage1",
                arm2_fasta=arm2_fa,
                msa_json=None,
                steps=90,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
            )
            by_arm = {c["arm"]: c for c in cfgs}
            self.assertEqual(set(by_arm), {"7A_lmpnn", "7B_carb"})
            for arm_k, c in by_arm.items():
                self.assertEqual(c["target_n_pos"], 189)
                self.assertEqual(c["glycoform"], "A3G3F")
                self.assertTrue(c["include_bare"])
                self.assertEqual(c["lazy_bare_interval"], 5)
                self.assertEqual(c["align_res_range"], [139, 201])
                self.assertEqual(c["sushi4_res_range"], [139, 201])
                self.assertEqual(c["ctld_res_range"], [1, 129])
                self.assertIsNone(c["ctld_clash_ref_cif"])
                self.assertEqual(c["ctld_clash_weight"], 0.0)
                self.assertEqual(c["w_arm2_ctld"], 0.05)
                self.assertEqual(c["w_arm2_ctld_trigger"], 0.25)
                self.assertEqual(c["w1_ipsae_glyco"], 2.0)
                self.assertEqual(c["w2_delta_iptm"], 1.2)
                self.assertEqual(c["w3_delta_ipsae"], 1.5)
                self.assertEqual(c["w4_hbonds_glycan"], 0.05)
                self.assertEqual(c["w5_rmsd_core"], 0.05)
                self.assertEqual(c["w_glycan_contacts"], 0.25)
                self.assertEqual(c["w_nonstem_sugars"], 0.25)
                self.assertEqual(c["w_ch_pi"], 0.25)
                self.assertEqual(c["w_binder_plddt"], 0.40)
                self.assertEqual(c["w_stereo_penalty"], 0.0)
                self.assertEqual(c["w_rg_penalty"], 0.50)
                self.assertEqual(c["w_excess_sushi4"], 0.03)
                self.assertEqual(c["sushi4_max_contacts"], 14)
                self.assertEqual(c["mask_refresh_interval"], 15)
                self.assertEqual(c["p_nonint"], 0.15)
                self.assertFalse(c["allow_init_forbidden"])
                self.assertEqual(c["T_init"], 0.03)
                self.assertEqual(c["half_life"], 45.0)
                self.assertEqual(c["ref_cif"], str(ref_cif))
                self.assertTrue(c["save_accepted_cifs"])

            self.assertEqual(by_arm["7A_lmpnn"]["mutation_method"], "ligand_mpnn_biased")
            self.assertEqual(by_arm["7A_lmpnn"]["mutation_rate"], "3-1")
            self.assertEqual(by_arm["7A_lmpnn"]["mpnn_refresh_interval"], 5)
            self.assertEqual(by_arm["7A_lmpnn"]["mpnn_temp"], 0.3)
            self.assertEqual(by_arm["7B_carb"]["mutation_method"], "carb_blosum")
            self.assertEqual(by_arm["7B_carb"]["mutation_rate"], "2-1")
            self.assertEqual(by_arm["7B_carb"]["blosum_temp"], 1.0)

            # Checkpoint harvest unit test: enforce bare_evaluated==True, arm2_ctld_contacts==0, hamming>=4, 0 C/P/seq
            rdir = root / "traj_test"
            rdir.mkdir()
            bc_cif = rdir / "best_clean_glyco.cif"
            bc_cif.write_text("data_test\n", encoding="utf-8")
            step_cif = rdir / "step_0010_glyco.cif"
            step_cif.write_text("data_test\n", encoding="utf-8")

            s_best = "AAAA" + "D" * 20
            s_close = "AAAE" + "D" * 20      # hamming 1 (< 4) -> MUST skip!
            s_unbare = "EEEE" + "D" * 20     # hamming 4, higher J, bare_evaluated=False -> MUST skip!
            s_ctld = "FFFF" + "D" * 20       # hamming 4, higher J, arm2_ctld_contacts=3 -> MUST skip!
            s_dirty = "CCCC" + "D" * 20      # hamming 4, Cys -> MUST skip!
            s_valid2 = "QQQQ" + "D" * 20     # hamming 4, bare_evaluated=True, ctld=0, clean -> MUST select #2!

            (rdir / "best_clean_summary.json").write_text(
                json.dumps(
                    {
                        "best_sequence": s_best,
                        "best_J": 2.5,
                        "bare_evaluated": True,
                        "arm2_ctld_contacts": 0,
                        "best_metrics": {"J": 2.5, "bare_evaluated": True, "arm2_ctld_contacts": 0},
                        "best_cifs": {"glyco": str(bc_cif)},
                    }
                ),
                encoding="utf-8",
            )
            step_recs = [
                {"step": 1, "accepted": True, "bare_evaluated": False, "arm2_ctld_contacts": 0, "sequence": s_unbare, "J": 5.0, "glyco_cif": str(step_cif)},
                {"step": 2, "accepted": True, "bare_evaluated": True, "arm2_ctld_contacts": 3, "sequence": s_ctld, "J": 4.5, "glyco_cif": str(step_cif)},
                {"step": 3, "accepted": True, "bare_evaluated": True, "arm2_ctld_contacts": 0, "sequence": s_dirty, "J": 4.2, "glyco_cif": str(step_cif)},
                {"step": 4, "accepted": True, "bare_evaluated": True, "arm2_ctld_contacts": 0, "sequence": s_close, "J": 2.4, "glyco_cif": str(step_cif)},
                {"step": 10, "accepted": True, "bare_evaluated": True, "arm2_ctld_contacts": 0, "sequence": s_valid2, "J": 2.1, "glyco_cif": str(step_cif)},
            ]
            (rdir / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in step_recs) + "\n", encoding="utf-8")

            picked = w7.harvest_wave7_checkpoints(
                [{"arm": "7A_lmpnn", "seed_id": "p1_lmpnn4", "source_backbone": "w2a_bb02", "run_dir": str(rdir)}],
                max_per_traj=2,
                min_hamming=4,
            )
            self.assertEqual([p["sequence"] for p in picked], [s_best, s_valid2])
            self.assertEqual(picked[1]["stage1_cif"], str(step_cif))

    def test_stage1_to_stage2a_2b_split_and_master_report(self) -> None:
        """End-to-end Stage 1 -> Stage 2A (SolubleMPNN + arm2 + ReGlyco) -> Stage 2B (N523/N767 A3G3F, His6, mono, tmol)."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            out_dir = root / "w7"
            (run / "targets").mkdir(parents=True)
            arm2_seq = tw6._make_arm2_seq()
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            # Build 994-aa mature Factor C mock MSA JSON (starts at UniProt 26 -> index = uniprot - 26)
            full_fc = ["A"] * 994
            full_fc[436 - 26 : 436 - 26 + 215] = list(arm2_seq)
            full_fc[523 - 26] = "N"  # UniProt 523
            full_fc[767 - 26] = "N"  # UniProt 767
            msa_json = root / "msa_full_data.json"
            full_str = "".join(full_fc)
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

            seq1 = ("WYKQDEGRSTQ" * 7)[:68]
            seq2 = ("EYKQDEGRSTQ" * 7)[:68]
            ref1 = out_dir / "ref1.cif"
            ref2 = out_dir / "ref2.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(ref1, binder_seq=seq1, binder_mode="good", start_res=1, end_res=215)
            tw6._make_synthetic_arm2_a3g3f_chair_cif(ref2, binder_seq=seq2, binder_mode="good", start_res=1, end_res=215)
            gb.write_tsv(
                out_dir / "stage0_seeds.tsv",
                [
                    {"seed_id": "p1_lmpnn4", "source_design_id": "d1", "source_backbone": "w2a_bb02", "sequence": seq1, "ref_cif": str(ref1)},
                    {"seed_id": "p2_hybsol2", "source_design_id": "d2", "source_backbone": "w2a_bb02", "sequence": seq2, "ref_cif": str(ref2)},
                ],
            )

            # Stage 1 with single shared mock runner (3 steps, 4 trajectories)
            mock_runner = _Wave7MockAF3Runner()
            s1_res = w7.run_stage1_arm2_af3hall(
                run=run,
                out_dir=out_dir,
                msa_json=msa_json,
                steps=3,
                max_per_traj=2,
                min_hamming=4,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertEqual(s1_res["n_trajectories"], 4)
            self.assertGreaterEqual(s1_res["n_candidates"], 4)

            # Resumability: second Stage-1 call makes 0 new AF3 predictions
            calls_after_s1 = len(mock_runner.calls)
            w7.run_stage1_arm2_af3hall(
                run=run,
                out_dir=out_dir,
                msa_json=msa_json,
                steps=3,
                max_per_traj=2,
                min_hamming=4,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertEqual(len(mock_runner.calls), calls_after_s1)

            # Stage 2A prep: mock SolubleMPNN preserving <= 6A pocket
            def _fake_solmpnn(pdb_p, exterior, out_d, *, bnd_len, seen, target_n=1, fixed_res_1based=None, **kw):
                orig = next(iter(seen))
                fixed_set = set(fixed_res_1based or [])
                chars = list(orig)
                for p1_idx in exterior[:4]:
                    self.assertNotIn(p1_idx, fixed_set)
                    chars[p1_idx - 1] = "Q" if chars[p1_idx - 1] != "Q" else "E"
                cand = "".join(chars)
                v = gb.validate_glyco_binder_seq(cand, "ligandmpnn")
                return [(cand, v, 0.9, "clean")]

            with mock.patch.object(mc2, "_run_mpnn_with_sequon_rescue", side_effect=_fake_solmpnn):
                rc = w7.cmd_stage2a_prep(
                    argparse.Namespace(
                        run=str(run), out_dir=str(out_dir), arm2_fasta="", msa_json=str(msa_json), interface_dist=6.0
                    )
                )
                self.assertEqual(rc, 0)

            s2_dir = out_dir / "stage2"
            s2a_designs = gb.read_tsv(s2_dir / "stage2a_designs.tsv")
            self.assertEqual(len(s2a_designs), 2 * s1_res["n_candidates"])
            for r in s2a_designs:
                self.assertEqual(proposals.cp_count(r["sequence"]), 0)
                self.assertEqual(proposals.sequon_count(r["sequence"]), 0)

            # Stage 2A AF3 + ReGlyco prep + mock ReGlyco output
            c2a = w7.run_stage2a_af3(s2_dir, runner=mock_runner)
            self.assertEqual(c2a["a3g3f"], len(s2a_designs))
            self.assertEqual(c2a["bare"], len(s2a_designs))
            self.assertEqual(c2a["a1g0f"], len(s2a_designs))

            w7.cmd_stage2a_prep_reglyco(argparse.Namespace(out_dir=str(out_dir)))
            rg_out = s2_dir / "reglyco_out"
            rg_out.mkdir(parents=True, exist_ok=True)
            gb.write_tsv(
                rg_out / "scores.tsv",
                [
                    {
                        "complex": r["design_id"],
                        "glycan": "A3G3F",
                        "clash_frac_17": "0.0800",
                        "median_mind": "2.4000",
                        "block_score": "0.7500",
                    }
                    for r in s2a_designs
                ],
            )

            # Stage 2A selection -> Stage 2B finalist prep (<= 6 finalists)
            w7.cmd_stage2a_select_and_prep_2b(
                argparse.Namespace(
                    run=str(run), out_dir=str(out_dir), arm2_fasta="", msa_json=str(msa_json), max_finalists=6
                )
            )
            finalists = gb.read_tsv(s2_dir / "stage2b_finalists.tsv")
            self.assertGreaterEqual(len(finalists), 1)
            self.assertLessEqual(len(finalists), 6)

            # Verify N523 & N767 decoy JSONs strictly use 12-sugar A3G3F (NOT A3G0F)!
            for ddir_name in ("af3_n523_in", "af3_n767_in"):
                jfiles = sorted((s2_dir / ddir_name).glob("*.json"))
                self.assertEqual(len(jfiles), len(finalists))
                jdata = json.loads(jfiles[0].read_text(encoding="utf-8"))
                ligs = [e["ligand"]["ccdCodes"][0] for e in jdata["sequences"] if "ligand" in e]
                self.assertEqual(len(ligs), 12)
                self.assertEqual(ligs.count("GAL"), 3)

            # Verify His6 JSONs (N_his + C_his on arm2 + A3G3F)
            ht_files = sorted((s2_dir / "af3_histag_in").glob("*.json"))
            self.assertEqual(len(ht_files), 2 * len(finalists))

            # Run Stage 2B AF3
            c2b = w7.run_stage2b_af3(s2_dir, runner=mock_runner)
            self.assertEqual(c2b["n523"], len(finalists))
            self.assertEqual(c2b["n767"], len(finalists))
            self.assertEqual(c2b["a3g0f"], len(finalists))
            self.assertEqual(c2b["mono"], len(finalists))
            self.assertEqual(c2b["histag"], 2 * len(finalists))

            # Mock tmol_scored.tsv + relaxed CIF on top finalist -> stage2_report
            top_fin = finalists[0]
            rel_dir = s2_dir / "tmol_relaxed"
            rel_dir.mkdir(parents=True, exist_ok=True)
            tw6._make_synthetic_arm2_a3g3f_chair_cif(
                rel_dir / f"{top_fin['design_id']}_glyco_relaxed.cif",
                binder_seq=top_fin["sequence"],
                binder_mode="good",
                start_res=1,
                end_res=215,
            )
            gb.write_tsv(
                s2_dir / "tmol_scored.tsv",
                [
                    {
                        "design_id": top_fin["design_id"],
                        "sc_python": "0.6800",
                        "tmol_E_int_glyco": "-65.0000",
                        "tmol_E_int_bare": "-15.0000",
                        "delta_e_tmol": "-50.0000",
                        "biotite_dSASA": "1350.0",
                        "tmol_E_per_dSASA_x100": "-4.8100",
                        "post_relax_stereo_ok": "1",
                    }
                ],
            )

            w7.cmd_stage2_report(argparse.Namespace(out_dir=str(out_dir)))
            master = gb.read_tsv(out_dir / "wave7_master.tsv")
            self.assertEqual(len(master), len(s2a_designs))
            top_m = next(r for r in master if r["design_id"] == top_fin["design_id"])
            self.assertEqual(top_m["is_finalist"], "1")
            self.assertEqual(top_m["post_relax_ring_pucker_ok"], "1")
            self.assertEqual(top_m["post_relax_stereo_ok"], "1")
            self.assertEqual(top_m["post_relax_stereo_reasons"], "")
            self.assertNotEqual(top_m["decoy_n523_iptm"], "")
            self.assertNotEqual(top_m["decoy_n767_iptm"], "")
            self.assertNotEqual(top_m["histag_n_iptm"], "")
            self.assertNotEqual(top_m["histag_c_iptm"], "")
            self.assertNotEqual(top_m["mono_plddt"], "")
            self.assertEqual(top_m["go_nogo_pass"], "1")

            w7_sum = json.loads((out_dir / "wave7_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(w7_sum["go_nogo_decision"], "GO")
            self.assertGreaterEqual(w7_sum["n_go_nogo_pass"], 1)

    def test_cli_build_parser_and_shell_runner_gate_b(self) -> None:
        """Verify all Wave 7 CLI subcommands, --seed precedence, bash -n, and check_stage_runner."""
        parser = w7.build_parser()
        runner_sh = DESIGN_DIR / "run_n624_glyco_wave7.sh"
        runner_txt = runner_sh.read_text(encoding="utf-8")

        invocations = [
            ("stage0_arm2_baseline", ["stage0_arm2_baseline", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
            ("stage1_arm2_af3hall", ["stage1_arm2_af3hall", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7", "--steps", "90"]),
            ("stage2a_prep", ["stage2a_prep", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
            ("stage2a_af3", ["stage2a_af3", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
            ("stage2a_prep_reglyco", ["stage2a_prep_reglyco", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
            ("stage2a_select_and_prep_2b", ["stage2a_select_and_prep_2b", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
            ("stage2b_af3", ["stage2b_af3", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
            ("stage2_report", ["stage2_report", "--out-dir", "<DATA_ROOT>/pd/runs/r/w7"]),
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


if __name__ == "__main__":
    unittest.main()
