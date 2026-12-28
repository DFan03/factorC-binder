#!/usr/bin/env python3
"""Offline unit tests for Wave 8 (`n624_glyco_wave8.py` + `run_n624_glyco_wave8.sh`)."""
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
import n624_glyco_wave8 as w8  # noqa: E402
import test_n624_glyco_wave6 as tw6  # noqa: E402
from af3_hall import proposals, structure  # noqa: E402


class _Wave8MockAF3Runner:
    """Deterministic offline AF3 mock for 215-aa arm2, N523/N767 A3G3F decoys, monomer, and His6."""

    def __init__(
        self,
        *,
        iptm_by_seq: dict[str, float] | None = None,
        bare_iptm_by_seq: dict[str, float] | None = None,
        n523_iptm_by_seq: dict[str, float] | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.iptm_by_seq = dict(iptm_by_seq or {})
        self.bare_iptm_by_seq = dict(bare_iptm_by_seq or {})
        self.n523_iptm_by_seq = dict(n523_iptm_by_seq or {})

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

        seed_jitter = 0.01 * (seed_val - 1)
        if t_len != 215:
            iptm_b = self.n523_iptm_by_seq.get(b_seq, 0.14)
            pae_val = 19.0
        elif not is_glyco:
            iptm_b = self.bare_iptm_by_seq.get(b_seq, 0.16 + 0.5 * seed_jitter)
            pae_val = 15.0
        elif len(ligs) == 7:
            iptm_b = 0.42
            pae_val = 9.0
        elif len(ligs) == 9:
            iptm_b = 0.58
            pae_val = 5.0
        else:
            wy_bonus = min(0.08, 0.006 * (b_seq.count("W") + b_seq.count("Y")))
            iptm_b = self.iptm_by_seq.get(b_seq, min(0.88, 0.68 + wy_bonus + seed_jitter))
            pae_val = 2.8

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


def _make_mock_wave7_master(
    path: pathlib.Path,
    seqs: dict[str, str],
    ref_cif: pathlib.Path | None = None,
) -> None:
    rows = []
    for sid, w7_id, arm, _ in w8.WAVE8_SEED_SPECS:
        rows.append(
            {
                "design_id": w7_id,
                "source_backbone": "w2a_bb02",
                "sequence": seqs[sid],
                "holo_struct": str(ref_cif) if ref_cif is not None else "",
            }
        )
    gb.write_tsv(path, rows)


def _write_synthetic_full_bare_cif(
    path: pathlib.Path,
    arm2_cif: pathlib.Path,
    *,
    s4_start_res: int = 350,
) -> None:
    """Create a synthetic full-enzyme Chain A CIF embedding Sushi4 (`139..201` of `arm2_cif`) at arbitrary offset `s4_start_res`."""
    atoms = w3.parse_mmcif_heavy_atoms(arm2_cif)
    header = [
        "data_full_bare",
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
    lines = list(header)
    aid = 1
    # Prepend 10 non-Sushi4 residues far away at (-80, -80, -80)
    for idx in range(10):
        rn = s4_start_res - 10 + idx
        x, y, z = -80.0 + idx * 3.8, -80.0, -80.0
        lines.append(f"ATOM {aid} N N . ALA A 1 {rn} ? {x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} ALA A 1")
        aid += 1
        lines.append(f"ATOM {aid} C CA . ALA A 1 {rn} ? {x+1.2:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} ALA A 1")
        aid += 1

    # Embed exact Sushi4 (139..201 of arm2 Chain A) shifted to s4_start_res..s4_start_res+62
    for a in atoms:
        if a["group"] == "ATOM" and a["chain"] == "A" and 139 <= int(a["resnum"]) <= 201:
            new_rn = s4_start_res + (int(a["resnum"]) - 139)
            x, y, z = a["xyz"]
            comp = a["comp"]
            an = a["atom"]
            el = a["elem"] or an[0]
            lines.append(
                f"ATOM {aid} {el} {an} . {comp} A 1 {new_rn} ? {x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {new_rn} {comp} A 1"
            )
            aid += 1

    # Append 10 non-Sushi4 residues far away at (+80, +80, +80)
    for idx in range(10):
        rn = s4_start_res + 63 + idx
        x, y, z = 80.0 + idx * 3.8, 80.0, 80.0
        lines.append(f"ATOM {aid} N N . VAL A 1 {rn} ? {x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} VAL A 1")
        aid += 1
        lines.append(f"ATOM {aid} C CA . VAL A 1 {rn} ? {x+1.2:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} VAL A 1")
        aid += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _arm2_seq_matching_cif(cif_path: pathlib.Path) -> str:
    """Extract the 215-aa Chain A sequence from a synthetic CIF and ensure N523 at index 87."""
    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    _, seq = w8._chain_residues_and_seq(atoms, chain="A")
    arr = list(seq)
    if len(arr) >= 88:
        arr[87] = "N"
    return "".join(arr)


class TestN624GlycoWave8(unittest.TestCase):
    def test_load_wave8_seeds_real_and_hygiene_validation(self) -> None:
        """Load the 4 Wave 7 leads (0 C/P/sequon, holo_struct->ref_cif) and reject dirty seeds."""
        real_w7 = REPO_ROOT / "glyco_binders" / "results" / "wave7_arm2_a3g3f_hall" / "wave7_master.tsv"
        if real_w7.exists():
            seeds = w8.load_wave8_seeds(real_w7)
            self.assertEqual(len(seeds), 4)
            self.assertEqual([s["seed_id"] for s in seeds], ["w7_h1_7a", "w7_h1_7b", "w7_h2_7a", "w7_h1_7b_sol"])
            self.assertEqual([s["arm"] for s in seeds], ["8A_lmpnn", "8B_carb", "8A_lmpnn", "8A_lmpnn"])
            self.assertEqual(
                [s["mutation_method"] for s in seeds],
                ["ligand_mpnn_biased", "carb_blosum", "ligand_mpnn_biased", "ligand_mpnn_biased"],
            )
            for s in seeds:
                self.assertEqual(s["mutation_rate"], "2-1")
                self.assertEqual(s["cys_cnt"], 0)
                self.assertEqual(s["pro_cnt"], 0)
                self.assertEqual(s["sequon_cnt"], 0)
                self.assertEqual(proposals.cp_count(s["sequence"]), 0)
                self.assertEqual(proposals.sequon_count(s["sequence"]), 0)
                self.assertTrue(s["ref_cif"])

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dirty_tsv = root / "w7_dirty.tsv"
            seqs = {
                "w7_h1_7a": "CNST" + "A" * 64,  # violates C & sequon!
                "w7_h1_7b": "ADEFGHIK" * 8,
                "w7_h2_7a": "BDEFGHIK".replace("B", "E") * 8,
                "w7_h1_7b_sol": "ADEFGHIK" * 8,
            }
            _make_mock_wave7_master(dirty_tsv, seqs)
            with self.assertRaises(ValueError):
                w8.load_wave8_seeds(dirty_tsv)

    def test_wave8_stage1_config_and_checkpoint_harvest_prioritization(self) -> None:
        """Verify 3-state config keys, N523 extraction, and decoy_n523<=0.35 checkpoint prioritization."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            arm2_seq = tw6._make_arm2_seq()
            arm2_fa = root / "arm2.fasta"
            arm2_fa.write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            n523_seq = ("A" * 50) + "N" + ("D" * 50)
            n523_fa = root / "n523.fasta"
            n523_fa.write_text(f">n523\n{n523_seq}\n", encoding="utf-8")
            self.assertEqual(w8._resolve_n523_seq(None, str(n523_fa)), n523_seq)

            ref_cif = root / "ref.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(ref_cif, binder_seq="ADEFGHIK" * 8, start_res=1, end_res=215)

            cfg = w8.build_wave8_stage1_config(
                {
                    "seed_id": "w7_h1_7a",
                    "arm": "8A_lmpnn",
                    "mutation_method": "ligand_mpnn_biased",
                    "mutation_rate": "2-1",
                    "source_backbone": "w2a_bb02",
                    "sequence": "ADEFGHIK" * 8,
                    "ref_cif": str(ref_cif),
                },
                stage1_dir=root / "stage1",
                arm2_fasta=arm2_fa,
                n523_seq=n523_seq,
                msa_json=None,
                steps=90,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
            )
            self.assertEqual(cfg["target_n_pos"], 189)
            self.assertEqual(cfg["glycoform"], "A3G3F")
            self.assertTrue(cfg["include_bare"])
            self.assertEqual(cfg["decoy_n523_seq"], n523_seq)
            self.assertEqual(cfg["decoy_n523_n_pos"], 51)
            self.assertEqual(cfg["decoy_n523_glycoform"], "A3G3F")
            self.assertEqual(cfg["align_res_range"], [139, 201])
            self.assertEqual(cfg["sushi4_res_range"], [139, 201])
            self.assertEqual(cfg["ctld_res_range"], [1, 129])
            self.assertIsNone(cfg["ctld_clash_ref_cif"])
            self.assertEqual(cfg["ctld_clash_weight"], 0.0)
            self.assertEqual(cfg["w_arm2_ctld"], 0.05)
            self.assertEqual(cfg["w_arm2_ctld_trigger"], 0.25)
            self.assertEqual(cfg["T_init"], 0.02)
            self.assertEqual(cfg["half_life"], 45.0)
            self.assertEqual(cfg["temp_schedule"], "exp")
            self.assertEqual(cfg["steps"], 90)
            self.assertEqual(cfg["mutation_rate"], "2-1")
            self.assertEqual(cfg["mpnn_refresh_interval"], 5)
            self.assertEqual(cfg["mpnn_temp"], 0.3)
            self.assertEqual(cfg["blosum_temp"], 1.0)
            self.assertEqual(cfg["wf_cap_frac"], 0.12)
            self.assertEqual(cfg["mask_mode"], "interface")
            self.assertEqual(cfg["mask_states"], ["glyco"])
            self.assertEqual(cfg["interface_dist"], 6.5)
            self.assertEqual(cfg["p_nonint"], 0.10)
            self.assertEqual(cfg["mask_refresh_interval"], 15)
            self.assertEqual(cfg["lazy_bare_interval"], 5)
            self.assertEqual(cfg["exclude_aa"], "CP")
            self.assertTrue(cfg["forbid_sequon"])
            self.assertFalse(cfg["allow_init_forbidden"])
            self.assertTrue(cfg["save_accepted_cifs"])
            self.assertEqual(cfg["w1_ipsae_glyco"], 2.8)
            self.assertEqual(cfg["w2_delta_iptm"], 1.2)
            self.assertEqual(cfg["w3_delta_ipsae"], 1.8)
            self.assertEqual(cfg["w4_hbonds_glycan"], 0.05)
            self.assertEqual(cfg["w5_rmsd_core"], 0.05)
            self.assertEqual(cfg["w_glycan_contacts"], 0.25)
            self.assertEqual(cfg["w_nonstem_sugars"], 0.25)
            self.assertEqual(cfg["w_ch_pi"], 0.25)
            self.assertEqual(cfg["w_binder_plddt"], 0.40)
            self.assertEqual(cfg["w_stereo_penalty"], 0.0)
            self.assertEqual(cfg["w_rg_penalty"], 0.50)
            self.assertEqual(cfg["w_excess_sushi4"], 0.03)
            self.assertEqual(cfg["sushi4_max_contacts"], 16)
            self.assertEqual(cfg["w_decoy_n523"], 2.5)
            self.assertEqual(cfg["decoy_n523_floor"], 0.20)
            self.assertEqual(cfg["ref_cif"], str(ref_cif))

            # Harvest prioritization test:
            rdir = root / "traj"
            rdir.mkdir()
            cif1 = rdir / "best_clean_glyco.cif"
            cif2 = rdir / "step_0010_glyco.cif"
            cif1.write_text("data_1\n", encoding="utf-8")
            cif2.write_text("data_2\n", encoding="utf-8")

            s_high_n523 = "AAAA" + "D" * 20   # J=4.0, iptm_decoy_n523=0.45 (>0.35) -> tier 2 fallback
            s_low_n523_a = "EEEE" + "D" * 20  # J=2.8, iptm_decoy_n523=0.22 (<=0.35) -> #1
            s_low_n523_b = "FFFF" + "D" * 20  # J=2.4, iptm_decoy_n523=0.34 (<=0.35) -> #2
            s_no_decoy = "GGGG" + "D" * 20    # decoy_n523_evaluated=False -> MUST skip!
            s_no_bare = "HHHH" + "D" * 20     # bare_evaluated=False -> MUST skip!
            s_ctld = "IIII" + "D" * 20        # arm2_ctld_contacts=2 -> MUST skip!
            s_close = "EEEF" + "D" * 20       # hamming=1 from s_low_n523_a -> MUST skip!

            (rdir / "best_clean_summary.json").write_text(
                json.dumps(
                    {
                        "best_sequence": s_high_n523,
                        "best_J": 4.0,
                        "bare_evaluated": True,
                        "decoy_n523_evaluated": True,
                        "iptm_decoy_n523": 0.45,
                        "arm2_ctld_contacts": 0,
                        "best_metrics": {
                            "J": 4.0,
                            "bare_evaluated": True,
                            "decoy_n523_evaluated": True,
                            "iptm_decoy_n523": 0.45,
                            "arm2_ctld_contacts": 0,
                        },
                        "best_cifs": {"glyco": str(cif1)},
                    }
                ),
                encoding="utf-8",
            )
            step_recs = [
                {"step": 1, "accepted": True, "bare_evaluated": True, "decoy_n523_evaluated": False, "iptm_decoy_n523": 0.1, "arm2_ctld_contacts": 0, "sequence": s_no_decoy, "J": 6.0, "glyco_cif": str(cif2)},
                {"step": 2, "accepted": True, "bare_evaluated": False, "decoy_n523_evaluated": True, "iptm_decoy_n523": 0.1, "arm2_ctld_contacts": 0, "sequence": s_no_bare, "J": 6.0, "glyco_cif": str(cif2)},
                {"step": 3, "accepted": True, "bare_evaluated": True, "decoy_n523_evaluated": True, "iptm_decoy_n523": 0.1, "arm2_ctld_contacts": 2, "sequence": s_ctld, "J": 6.0, "glyco_cif": str(cif2)},
                {"step": 4, "accepted": True, "bare_evaluated": True, "decoy_n523_evaluated": True, "iptm_decoy_n523": 0.22, "arm2_ctld_contacts": 0, "sequence": s_low_n523_a, "J": 2.8, "glyco_cif": str(cif2)},
                {"step": 5, "accepted": True, "bare_evaluated": True, "decoy_n523_evaluated": True, "iptm_decoy_n523": 0.15, "arm2_ctld_contacts": 0, "sequence": s_close, "J": 2.7, "glyco_cif": str(cif2)},
                {"step": 6, "accepted": True, "bare_evaluated": True, "decoy_n523_evaluated": True, "iptm_decoy_n523": 0.34, "arm2_ctld_contacts": 0, "sequence": s_low_n523_b, "J": 2.4, "glyco_cif": str(cif2)},
            ]
            (rdir / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in step_recs) + "\n", encoding="utf-8")

            picked = w8.harvest_wave8_checkpoints(
                [{"arm": "8A_lmpnn", "seed_id": "w7_h1_7a", "source_backbone": "w2a_bb02", "run_dir": str(rdir)}],
                max_per_traj=3,
                min_hamming=4,
            )
            # Only 2 meet <=0.35 with hamming>=4, so #3 falls back to s_high_n523 (J=4.0)
            self.assertEqual([p["sequence"] for p in picked], [s_low_n523_a, s_low_n523_b, s_high_n523])

    def test_select_stage2b_finalists_primary_and_fallback(self) -> None:
        """Verify primary ranking penalty and fallback up to 4 sorted by lowest decoy_n523_iptm."""
        rows = [
            {"design_id": "d_ctld", "arm2_ctld_contacts": 1, "glycan_contacts_45": 30, "delta_vs_bare": 0.50, "decoy_n523_iptm": 0.10, "arm2_a3g3f_ipTM": 0.80, "glyco_ipSAE_total": 0.40},
            {"design_id": "d_hi_n523", "arm2_ctld_contacts": 0, "glycan_contacts_45": 25, "delta_vs_bare": 0.40, "decoy_n523_iptm": 0.38, "arm2_a3g3f_ipTM": 0.72, "glyco_ipSAE_total": 0.30},
            {"design_id": "d_mid_n523", "arm2_ctld_contacts": 0, "glycan_contacts_45": 12, "delta_vs_bare": 0.35, "decoy_n523_iptm": 0.36, "arm2_a3g3f_ipTM": 0.65, "glyco_ipSAE_total": 0.20},
            {"design_id": "d_pass_penalized", "arm2_ctld_contacts": 0, "glycan_contacts_45": 20, "delta_vs_bare": 0.45, "decoy_n523_iptm": 0.35, "arm2_a3g3f_ipTM": 0.70, "glyco_ipSAE_total": 0.25},
            {"design_id": "d_pass_clean", "arm2_ctld_contacts": 0, "glycan_contacts_45": 20, "delta_vs_bare": 0.45, "decoy_n523_iptm": 0.20, "arm2_a3g3f_ipTM": 0.68, "glyco_ipSAE_total": 0.25},
        ]
        sel = w8.select_stage2b_finalists(rows, max_finalists=6)
        # Primary: d_pass_clean (0.68+0.25+0.45-0 = 1.38) > d_pass_penalized (0.70+0.25+0.45-0.10 = 1.30)
        # Fallback (<6 primary -> top up to 4 sorted by lowest decoy_n523_iptm): d_mid_n523 (0.36), d_hi_n523 (0.38)
        self.assertEqual(
            [r["design_id"] for r in sel],
            ["d_pass_clean", "d_pass_penalized", "d_mid_n523", "d_hi_n523"],
        )
        self.assertEqual([r["selection_tier"] for r in sel], ["primary", "primary", "fallback", "fallback"])

    def test_full_enzyme_clash_dynamic_sushi4_offset(self) -> None:
        """Verify dynamic Sushi4 discovery in full_bare Chain A at arbitrary residue offset + clash detection."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            b_seq = ("WYKQDEGRSTQ" * 7)[:68]
            holo_clean = root / "holo_clean.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(holo_clean, binder_seq=b_seq, binder_mode="good", start_res=1, end_res=215)
            arm2_seq = _arm2_seq_matching_cif(holo_clean)

            full_bare = root / "full_bare.cif"
            _write_synthetic_full_bare_cif(full_bare, holo_clean, s4_start_res=350)

            res_clean = w8.compute_full_enzyme_clash(holo_clean, full_bare, arm2_seq=arm2_seq)
            self.assertEqual(res_clean["full_enzyme_s4_start_res"], 350)
            self.assertEqual(res_clean["full_enzyme_hv25"], 0)
            self.assertEqual(res_clean["full_enzyme_ca38"], 0)
            self.assertEqual(res_clean["full_enzyme_clash_ok"], 1)

            # Now place binder directly on top of the non-Sushi4 N-term residue at (-80, -80, -80)
            atoms_c = w3.parse_mmcif_heavy_atoms(holo_clean)
            c_lines = [
                "data_clash",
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
            for aid_i, a in enumerate(atoms_c, 1):
                if a["group"] != "ATOM":
                    continue
                x, y, z = (-80.0, -80.0, -80.0) if a["chain"] == "B" else tuple(a["xyz"])
                rn = int(a["resnum"])
                comp = a["comp"]
                ch = a["chain"]
                an = a["atom"]
                el = a["elem"] or an[0]
                eid = "1" if ch == "A" else "2"
                c_lines.append(
                    f"ATOM {aid_i} {el} {an} . {comp} {ch} {eid} {rn} ? {x:.3f} {y:.3f} {z:.3f} 1.00 85.00 {rn} {comp} {ch} 1"
                )
            holo_clash = root / "holo_clash.cif"
            holo_clash.write_text("\n".join(c_lines) + "\n", encoding="utf-8")

            res_clash = w8.compute_full_enzyme_clash(holo_clash, full_bare, arm2_seq=arm2_seq)
            self.assertEqual(res_clash["full_enzyme_s4_start_res"], 350)
            self.assertGreater(res_clash["full_enzyme_hv25"], 0)
            self.assertGreater(res_clash["full_enzyme_ca38"], 0)
            self.assertEqual(res_clash["full_enzyme_clash_ok"], 0)

    def test_end_to_end_wave8_3state_stage2_chai1_sc_fallback_and_report(self) -> None:
        """End-to-end Stage 1 (3-state) -> Stage 2A (direct only) -> Stage 2B (3-seed, Chai-1, SC fallback, clash, GO/NO-GO)."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            run = root / "run"
            out_dir = root / "w8"
            (run / "targets").mkdir(parents=True)
            seqs = {
                "w7_h1_7a": ("WYKQDEGRSTQ" * 7)[:68],
                "w7_h1_7b": ("EYKQDEGRSTQ" * 7)[:68],
                "w7_h2_7a": ("DYKQDEGRSTQ" * 7)[:68],
                "w7_h1_7b_sol": ("KYKQDEGRSTQ" * 7)[:68],
            }
            ref_cif = root / "ref_w7.cif"
            tw6._make_synthetic_arm2_a3g3f_chair_cif(ref_cif, binder_seq=seqs["w7_h1_7a"], binder_mode="good", start_res=1, end_res=215)
            arm2_seq = _arm2_seq_matching_cif(ref_cif)
            (run / "targets" / "arm2_436_650.fasta").write_text(f">arm2\n{arm2_seq}\n", encoding="utf-8")

            # Build 994-aa mature Factor C mock MSA JSON (starts at UniProt 26)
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
            w7_tsv = root / "wave7_master.tsv"
            _make_mock_wave7_master(w7_tsv, seqs, ref_cif=ref_cif)

            full_bare_cif = root / "full_bare.cif"
            _write_synthetic_full_bare_cif(full_bare_cif, ref_cif, s4_start_res=512)

            mock_runner = _Wave8MockAF3Runner()
            s1_res = w8.run_stage1_3state_af3hall(
                run=run,
                out_dir=out_dir,
                wave7_master_tsv=w7_tsv,
                msa_json=msa_json,
                steps=2,
                max_per_traj=3,
                min_hamming=4,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertEqual(s1_res["n_trajectories"], 4)
            self.assertGreaterEqual(s1_res["n_candidates"], 4)
            self.assertLessEqual(s1_res["n_candidates"], 12)

            # Resumability: second call makes 0 new AF3 predictions
            calls_s1 = len(mock_runner.calls)
            w8.run_stage1_3state_af3hall(
                run=run,
                out_dir=out_dir,
                wave7_master_tsv=w7_tsv,
                msa_json=msa_json,
                steps=2,
                max_per_traj=3,
                min_hamming=4,
                tmp_root=str(root),
                jax_cache_dir=str(root / "jax"),
                runner=mock_runner,
            )
            self.assertEqual(len(mock_runner.calls), calls_s1)

            # Stage 2A prep: direct variants only (NO SolubleMPNN)
            rc_2ap = w8.cmd_stage2a_prep(
                argparse.Namespace(
                    run=str(run), out_dir=str(out_dir), arm2_fasta="", n523_fasta="", msa_json=str(msa_json)
                )
            )
            self.assertEqual(rc_2ap, 0)
            s2_dir = out_dir / "stage2"
            s2a_designs = gb.read_tsv(s2_dir / "stage2a_designs.tsv")
            self.assertEqual(len(s2a_designs), s1_res["n_candidates"])
            self.assertTrue(all(r["variant_type"] == "direct" for r in s2a_designs))

            # Stage 2A AF3: arm2+A3G3F, arm2+bare, N523+A3G3F
            c2a = w8.run_stage2a_af3(s2_dir, runner=mock_runner)
            self.assertEqual(c2a["a3g3f"], len(s2a_designs))
            self.assertEqual(c2a["bare"], len(s2a_designs))
            self.assertEqual(c2a["n523"], len(s2a_designs))

            w8.cmd_stage2a_prep_reglyco(argparse.Namespace(out_dir=str(out_dir)))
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

            # Stage 2A select + Stage 2B prep
            w8.cmd_stage2a_select_and_prep_2b(
                argparse.Namespace(
                    run=str(run), out_dir=str(out_dir), arm2_fasta="", n767_fasta="", msa_json=str(msa_json), max_finalists=6
                )
            )
            finalists = gb.read_tsv(s2_dir / "stage2b_finalists.tsv")
            self.assertGreaterEqual(len(finalists), 1)
            self.assertLessEqual(len(finalists), 6)

            c2b = w8.run_stage2b_af3(s2_dir, runner=mock_runner)
            self.assertEqual(c2b["a3g3f_s2"], len(finalists))
            self.assertEqual(c2b["a3g3f_s3"], len(finalists))
            self.assertEqual(c2b["bare_s2"], len(finalists))
            self.assertEqual(c2b["bare_s3"], len(finalists))
            self.assertEqual(c2b["a1g0f"], len(finalists))
            self.assertEqual(c2b["a3g0f"], len(finalists))
            self.assertEqual(c2b["n767"], len(finalists))
            self.assertEqual(c2b["mono"], len(finalists))
            self.assertEqual(c2b["histag"], 2 * len(finalists))

            # Mock Chai-1 on Top <= 4 finalists (including graceful per-design exception on 2nd if >=2)
            def _mock_chai1_infer(*, fasta_file: pathlib.Path, output_dir: pathlib.Path, constraint_path=None, **kw):
                output_dir.mkdir(parents=True, exist_ok=True)
                if len(finalists) >= 2 and finalists[1]["design_id"].lower() in output_dir.name:
                    raise RuntimeError("simulated chai1 OOM")
                is_bare = constraint_path is None
                if is_bare:
                    pair = np.array([[0.0, 0.14], [0.14, 0.0]], dtype=np.float32)
                else:
                    pair = np.array([[0.0, 0.58, 0.30], [0.58, 0.0, 0.68], [0.30, 0.68, 0.0]], dtype=np.float32)
                np.savez(
                    output_dir / "scores.model_idx_0.npz",
                    per_chain_pair_iptm=pair,
                    iptm=np.array([0.65 if not is_bare else 0.14], dtype=np.float32),
                    ptm=np.array([0.78], dtype=np.float32),
                )

            c1_rows = w8.run_stage2b_chai1(
                run=run,
                out_dir=out_dir,
                max_chai1=4,
                run_inference_fn=_mock_chai1_infer,
            )
            self.assertEqual(len(c1_rows), min(4, len(finalists)))
            self.assertEqual(c1_rows[0]["chai1_glyco_ipTM"], "0.6800")
            self.assertEqual(c1_rows[0]["chai1_bare_ipTM"], "0.1400")
            self.assertEqual(c1_rows[0]["chai1_delta_ipTM"], "0.5400")
            if len(finalists) >= 2:
                self.assertIn("simulated chai1 OOM", c1_rows[1]["chai1_error"])

            # Leave tmol_scored.tsv EMPTY for finalists[0] -> tests sc_python unrelaxed fallback ("af3_unrelaxed")!
            # Provide tmol_relaxed + sc_python for finalists[1] if >=2 -> tests "tmol_relaxed".
            tmol_rows: list[dict[str, Any]] = []
            if len(finalists) >= 2:
                fin1 = finalists[1]
                rel_dir = s2_dir / "tmol_relaxed"
                rel_dir.mkdir(parents=True, exist_ok=True)
                tw6._make_synthetic_arm2_a3g3f_chair_cif(
                    rel_dir / f"{fin1['design_id']}_glyco_relaxed.cif",
                    binder_seq=fin1["sequence"],
                    binder_mode="good",
                    start_res=1,
                    end_res=215,
                )
                tmol_rows.append(
                    {
                        "design_id": fin1["design_id"],
                        "sc_python": "0.6900",
                        "tmol_E_int_glyco": "-65.0",
                        "tmol_E_int_bare": "-15.0",
                        "delta_e_tmol": "-50.0",
                        "biotite_dSASA": "1350.0",
                        "tmol_E_per_dSASA_x100": "-4.81",
                        "post_relax_stereo_ok": "1",
                    }
                )
            gb.write_tsv(s2_dir / "tmol_scored.tsv", tmol_rows, ["design_id", "sc_python"] if not tmol_rows else None)

            w8.cmd_stage2_report(
                argparse.Namespace(
                    out_dir=str(out_dir),
                    run=str(run),
                    arm2_fasta="",
                    full_bare_cif=str(full_bare_cif),
                )
            )
            master = gb.read_tsv(out_dir / "wave8_master.tsv")
            self.assertEqual(len(master), len(s2a_designs))
            fin0_m = next(r for r in master if r["design_id"] == finalists[0]["design_id"])
            self.assertEqual(fin0_m["is_finalist"], "1")
            self.assertEqual(fin0_m["all_3seeds_ctld_zero"], "1")
            self.assertEqual(fin0_m["arm2_ctld_3seed_max"], "0")
            self.assertNotEqual(fin0_m["arm2_a3g3f_ipTM_s1"], "")
            self.assertNotEqual(fin0_m["arm2_a3g3f_ipTM_s2"], "")
            self.assertNotEqual(fin0_m["arm2_a3g3f_ipTM_s3"], "")
            self.assertGreater(float(fin0_m["arm2_a3g3f_ipTM_std"]), 0.0)
            self.assertEqual(fin0_m["sc_source"], "af3_unrelaxed")
            self.assertNotEqual(fin0_m["sc_python"], "")
            self.assertEqual(fin0_m["full_enzyme_clash_ok"], "1")
            self.assertEqual(fin0_m["full_enzyme_s4_start_res"], "512")
            self.assertEqual(fin0_m["chai1_delta_ipTM"], "0.5400")
            self.assertEqual(fin0_m["wave8_tier2_pass"], "1")

            if len(finalists) >= 2:
                fin1_m = next(r for r in master if r["design_id"] == finalists[1]["design_id"])
                self.assertEqual(fin1_m["sc_source"], "tmol_relaxed")
                self.assertEqual(fin1_m["sc_python"], "0.6900")

            # Verify go_nogo_pass vs wave8_tier2_pass gate behavior explicitly
            pass_row = {
                "sequence": seqs["w7_h1_7a"],
                "arm2_a3g3f_ipTM_mean": 0.62,
                "all_3seeds_ctld_zero": 1,
                "delta_vs_bare_3seed_mean": 0.40,
                "glyco_ipSAE_total_3seed_mean": 0.28,
                "decoy_n523_iptm": 0.25,
                "decoy_n767_iptm": 0.22,
                "reglyco_pass": 1,
                "sc_python": 0.67,
                "histag_pass": 1,
                "full_enzyme_clash_ok": 1,
                "post_relax_ring_pucker_ok": 1,
            }
            ev_pass = w8.evaluate_wave8_go_nogo(pass_row)
            self.assertEqual(ev_pass["go_nogo_pass"], 1)
            self.assertEqual(ev_pass["wave8_tier2_pass"], 1)

            tier2_only = dict(pass_row, arm2_a3g3f_ipTM_mean=0.57, delta_vs_bare_3seed_mean=0.28, glyco_ipSAE_total_3seed_mean=0.18, decoy_n523_iptm=0.33, sc_python=0.50, post_relax_ring_pucker_ok=0, glyco_ring_pucker_ok=0)
            ev_t2 = w8.evaluate_wave8_go_nogo(tier2_only)
            self.assertEqual(ev_t2["go_nogo_pass"], 0)
            self.assertEqual(ev_t2["wave8_tier2_pass"], 1)

            self.assertTrue((out_dir / "stage_summary.tsv").exists())
            w8_sum = json.loads((out_dir / "wave8_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(w8_sum["status"], "COMPLETE")

    def test_cli_build_parser_and_shell_runner_gate(self) -> None:
        """Verify all Wave 8 CLI subcommands, --seed precedence, bash -n, and check_stage_runner."""
        parser = w8.build_parser()
        runner_sh = DESIGN_DIR / "run_n624_glyco_wave8.sh"
        runner_txt = runner_sh.read_text(encoding="utf-8")

        invocations = [
            ("stage1_3state_af3hall", ["stage1_3state_af3hall", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8", "--steps", "90"]),
            ("stage2a_prep", ["stage2a_prep", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
            ("stage2a_af3", ["stage2a_af3", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
            ("stage2a_prep_reglyco", ["stage2a_prep_reglyco", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
            ("stage2a_select_and_prep_2b", ["stage2a_select_and_prep_2b", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
            ("stage2b_af3", ["stage2b_af3", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
            ("stage2b_chai1", ["stage2b_chai1", "--run", "<DATA_ROOT>/pd/runs/r", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
            ("stage2_report", ["stage2_report", "--out-dir", "<DATA_ROOT>/pd/runs/r/w8"]),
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
        self.assertIn("SKIP_CHAI1", runner_txt)
        self.assertNotIn(" /tmp/", runner_txt)


if __name__ == "__main__":
    unittest.main()
