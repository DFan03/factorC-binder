#!/usr/bin/env python3
"""Stage 1 Work Runner for Mini-Gal3 v2 Pilot: Native + Hybrid LigandMPNN/SolubleMPNN + Packing Gate."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave15_multivalent_s4lock as w15  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402

DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/mini_gal3_v2_pilot")
DEFAULT_MPNN_PY = Path("<DATA_ROOT>/miniforge3/envs/mpnn/bin/python")
DEFAULT_MPNN_DIR = Path("<DATA_ROOT>/pd/tools/LigandMPNN")
DEFAULT_LIG_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt")
DEFAULT_SOL_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt")
DEFAULT_SC_CKPT = Path("<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_sc_v_32_002_16.pt")


def _extract_chain_seq(struct_path: Path, chain_id: str = "B") -> str:
    cx = structure.load_structure(struct_path, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains.get(chain_id)
    if ch is None or ch.n_res == 0:
        raise ValueError(f"Missing chain {chain_id} in {struct_path}")
    return "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)


def _find_s36_resids_in_pdb(pdb_path: Path, chain_id: str = "B") -> tuple[list[int], list[int], list[int]]:
    """Return `(all_resids, motif_resids, surface_mutable_resids)` 1-based for `pdb_path`."""
    cx = structure.load_structure(pdb_path, target_chain="G", binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains[chain_id]
    seq = "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    s36_idx0 = seq.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
    if s36_idx0 < 0:
        raise ValueError(f"WT S3-S6 motif missing in {pdb_path}")
    motif_set = set(range(s36_idx0, s36_idx0 + mg3v2.GAL3_V2_LEN))
    rasa = mg3v2._compute_residue_rasa(ch, seq)

    # Protected core/pocket = S3-S6 + GAL neighbors (<=8 A) + S3-S6 neighbors (<=8 A) + buried (rASA < 0.35)
    prot_parts = [ch.xyz[ch.atom_res == ri] for ri in sorted(motif_set)]
    if "G" in cx.all_chains and len(cx.all_chains["G"].xyz) > 0:
        prot_parts.append(cx.all_chains["G"].xyz)
    pocket_xyz = np.vstack([p for p in prot_parts if len(p) > 0])

    all_resids = [int(ch.resids[i]) for i in range(ch.n_res)]
    motif_resids = [int(ch.resids[i]) for i in sorted(motif_set)]
    surf_mut_resids: list[int] = []
    for i in range(ch.n_res):
        if i in motif_set or rasa[i] < 0.35:
            continue
        pts = ch.xyz[ch.atom_res == i]
        if len(pts) == 0:
            continue
        d_min = float(np.linalg.norm(pts[:, None, :] - pocket_xyz[None, :, :], axis=-1).min())
        if d_min > 8.0:
            surf_mut_resids.append(int(ch.resids[i]))
    return all_resids, motif_resids, surf_mut_resids


def _build_stage1_apo_nmsa1_json(cand_id: str, sequence: str, seed: int) -> dict[str, Any]:
    seq = str(sequence).strip().upper()
    mg3v2.verify_v2_wt_motif_in_seq(seq, label=cand_id)
    return {
        "name": f"{cand_id}_apo",
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": f">A\n{seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }


def _build_stage1_controls(gal3_msa_json: Path, seed: int) -> list[dict[str, Any]]:
    pos_seq, pos_unp, _, _ = w14b.build_gal3_chimeric_msa_fields(
        gal3_mut_key="WT", tail_seq="", gal3_msa_json=gal3_msa_json
    )
    seq_7a = w16.GAL3C_7A_CTL_SEQ
    unp_7a = w14b._mask_a3m_positions(pos_unp, seq_7a, w16.GAL3C_7A_MASK_IDX0)
    return [
        {
            "cand_id": "ctl_pos_wt_gal3c_apo",
            "recipe_id": "control_pos",
            "is_control": True,
            "control_role": "pos_ctl",
            "sequence": pos_seq,
            "payload": {
                "name": "ctl_pos_wt_gal3c_apo",
                "modelSeeds": [int(seed)],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": pos_seq,
                            "unpairedMsa": pos_unp,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            },
        },
        {
            "cand_id": "ctl_neg_7a_gal3c_apo",
            "recipe_id": "control_neg",
            "is_control": True,
            "control_role": "neg_ctl",
            "sequence": seq_7a,
            "payload": {
                "name": "ctl_neg_7a_gal3c_apo",
                "modelSeeds": [int(seed) + 1],
                "dialect": "alphafold3",
                "version": 1,
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": seq_7a,
                            "unpairedMsa": unp_7a,
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ],
            },
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Stage 1 native+MPNN+packing gate on work for Mini-Gal3 v2 pilot.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--mpnn-py", type=Path, default=DEFAULT_MPNN_PY)
    ap.add_argument("--mpnn-dir", type=Path, default=DEFAULT_MPNN_DIR)
    ap.add_argument("--lig-ckpt", type=Path, default=DEFAULT_LIG_CKPT)
    ap.add_argument("--sol-ckpt", type=Path, default=DEFAULT_SOL_CKPT)
    ap.add_argument("--sc-ckpt", type=Path, default=DEFAULT_SC_CKPT)
    ap.add_argument("--gal3-msa-json", type=Path, default=mg3v2.DEFAULT_GAL3_MSA_JSON)
    ap.add_argument("--n-lig-seqs", type=int, default=2)
    ap.add_argument("--n-sol-seqs", type=int, default=2)
    ap.add_argument("--max-per-bb", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    run_dir: Path = args.run_dir
    s1_dir = run_dir / "stage1_monomer"
    pdb_dir = s1_dir / "mpnn_pdbs"
    lig_out = s1_dir / "ligandmpnn_batch_out"
    sol_out = s1_dir / "solublempnn_batch_out"
    af3_in_dir = s1_dir / "af3_apo_inputs"
    for d in (s1_dir, pdb_dir, lig_out, sol_out, af3_in_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in af3_in_dir.glob("*.json"):
        old.unlink()

    mf = json.loads((run_dir / "v2_rfd4_manifest.json").read_text(encoding="utf-8"))
    bb_records: list[dict[str, Any]] = []
    for rid in ("v2_cterm_3h", "v2_split_nc_3h"):
        cifs = sorted((run_dir / "stage0_rfd4_out" / rid / "inference_samples").glob("*/*_generated.cif"))
        for p in cifs:
            bb_records.append({"recipe_id": rid, "bb_id": p.stem.replace("_generated", ""), "cif_path": p})

    print(f"Found {len(bb_records)} Stage 0 RFD4 backbones", flush=True)

    # 1. Convert all 128 CIFs -> MPNN PDBs & evaluate native RFD4 co-designed packing
    pdb_multi: dict[str, str] = {}
    lig_fixed_multi: dict[str, str] = {}
    bb_by_stem: dict[str, dict[str, Any]] = {}
    native_rows: list[dict[str, Any]] = []

    for rec in bb_records:
        bb_cif: Path = rec["cif_path"]
        bb_id = rec["bb_id"]
        bb_pdb = pdb_dir / f"{bb_id}.pdb"
        w15.convert_rfd4_cif_to_mpnn_pdb(bb_cif, bb_pdb, design_chain="B", target_chain="G")
        all_res, motif_res, surf_mut_res = _find_s36_resids_in_pdb(bb_pdb, chain_id="B")
        pdb_multi[str(bb_pdb)] = ""
        lig_fixed_multi[str(bb_pdb)] = " ".join(f"B{r}" for r in motif_res)
        bb_by_stem[bb_id] = {
            **rec,
            "bb_pdb": bb_pdb,
            "all_resids": all_res,
            "motif_resids": motif_res,
            "surf_mut_resids": surf_mut_res,
        }

        # Evaluate native co-design FIRST
        try:
            nat_seq = _extract_chain_seq(bb_cif, chain_id="B")
            nat_pack = mg3v2.evaluate_v2_stage1_packing(bb_cif, chain_id="B", gal_chain="G")
            native_rows.append(
                {
                    "cand_id": f"{bb_id}_nat",
                    "bb_id": bb_id,
                    "recipe_id": rec["recipe_id"],
                    "seq_source": "rfd4_native",
                    "is_rfd4_native": True,
                    "sequence": nat_seq,
                    "struct_path": str(bb_cif),
                    **nat_pack,
                }
            )
        except Exception as exc:
            native_rows.append(
                {
                    "cand_id": f"{bb_id}_nat",
                    "bb_id": bb_id,
                    "recipe_id": rec["recipe_id"],
                    "seq_source": "rfd4_native",
                    "is_rfd4_native": True,
                    "sequence": "",
                    "struct_path": str(bb_cif),
                    "packing_pass": False,
                    "reject_reasons": [f"native_hygiene_or_motif_error:{exc}"],
                }
            )

    lig_multi_json = s1_dir / "lig_pdb_multi.json"
    lig_fixed_json = s1_dir / "lig_fixed_multi.json"
    lig_multi_json.write_text(json.dumps(pdb_multi, indent=2) + "\n", encoding="utf-8")
    lig_fixed_json.write_text(json.dumps(lig_fixed_multi, indent=2) + "\n", encoding="utf-8")

    # 2. Run batched LigandMPNN (--pack_side_chains 1) once across all 128 backbones
    done_lig = s1_dir / ".done_ligandmpnn"
    if not done_lig.exists():
        lig_cmd = [
            "flock",
            "-s",
            "<DATA_ROOT>/tmp/wave12_gpu.lock",
            str(args.mpnn_py),
            str(args.mpnn_dir / "run.py"),
            "--model_type",
            "ligand_mpnn",
            "--checkpoint_ligand_mpnn",
            str(args.lig_ckpt),
            "--ligand_mpnn_use_atom_context",
            "1",
            "--ligand_mpnn_use_side_chain_context",
            "1",
            "--pdb_path_multi",
            str(lig_multi_json),
            "--fixed_residues_multi",
            str(lig_fixed_json),
            "--chains_to_design",
            "B",
            "--omit_AA",
            "CP",
            "--out_folder",
            str(lig_out),
            "--batch_size",
            str(int(args.n_lig_seqs)),
            "--number_of_batches",
            "1",
            "--temperature",
            "0.20",
            "--seed",
            str(int(args.seed)),
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(args.sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res_l = subprocess.run(lig_cmd, cwd=str(args.mpnn_dir), text=True, capture_output=True)
        if res_l.returncode != 0:
            raise RuntimeError(f"LigandMPNN failed:\n{res_l.stdout}\n{res_l.stderr}")
        done_lig.write_text(mg3v2._utc_now() + "\n", encoding="utf-8")

    # 3. Run SolubleMPNN surface polish (--pack_side_chains 1) on Pass-1 packed PDBs
    sol_multi: dict[str, str] = {}
    sol_fixed_multi: dict[str, str] = {}
    lig_packed_dir = lig_out / "packed"
    lig_eval_rows: list[dict[str, Any]] = []
    for bb_id, bmeta in bb_by_stem.items():
        packed_pdbs = sorted(lig_packed_dir.glob(f"{bb_id}_packed_*.pdb"))
        surf_set = set(bmeta["surf_mut_resids"])
        fixed_for_sol = [r for r in bmeta["all_resids"] if r not in surf_set]
        fixed_str = " ".join(f"B{r}" for r in fixed_for_sol)
        for idx_p, ppdb in enumerate(packed_pdbs, start=1):
            sol_multi[str(ppdb)] = ""
            sol_fixed_multi[str(ppdb)] = fixed_str
            try:
                pseq = _extract_chain_seq(ppdb, chain_id="B")
                pack_rep = mg3v2.evaluate_v2_stage1_packing(ppdb, chain_id="B", gal_chain="G")
                lig_eval_rows.append(
                    {
                        "cand_id": f"{bb_id}_lig{idx_p:02d}",
                        "bb_id": bb_id,
                        "recipe_id": bmeta["recipe_id"],
                        "seq_source": "ligand_mpnn",
                        "is_rfd4_native": False,
                        "sequence": pseq,
                        "struct_path": str(ppdb),
                        **pack_rep,
                    }
                )
            except Exception as exc:
                lig_eval_rows.append(
                    {
                        "cand_id": f"{bb_id}_lig{idx_p:02d}",
                        "bb_id": bb_id,
                        "recipe_id": bmeta["recipe_id"],
                        "seq_source": "ligand_mpnn",
                        "is_rfd4_native": False,
                        "sequence": "",
                        "struct_path": str(ppdb),
                        "packing_pass": False,
                        "reject_reasons": [f"lig_error:{exc}"],
                    }
                )

    sol_multi_json = s1_dir / "sol_pdb_multi.json"
    sol_fixed_json = s1_dir / "sol_fixed_multi.json"
    sol_multi_json.write_text(json.dumps(sol_multi, indent=2) + "\n", encoding="utf-8")
    sol_fixed_json.write_text(json.dumps(sol_fixed_multi, indent=2) + "\n", encoding="utf-8")

    done_sol = s1_dir / ".done_solublempnn"
    if sol_multi and not done_sol.exists():
        sol_cmd = [
            "flock",
            "-s",
            "<DATA_ROOT>/tmp/wave12_gpu.lock",
            str(args.mpnn_py),
            str(args.mpnn_dir / "run.py"),
            "--model_type",
            "soluble_mpnn",
            "--checkpoint_soluble_mpnn",
            str(args.sol_ckpt),
            "--pdb_path_multi",
            str(sol_multi_json),
            "--fixed_residues_multi",
            str(sol_fixed_json),
            "--chains_to_design",
            "B",
            "--omit_AA",
            "CP",
            "--out_folder",
            str(sol_out),
            "--batch_size",
            str(int(args.n_sol_seqs)),
            "--number_of_batches",
            "1",
            "--temperature",
            "0.20",
            "--seed",
            str(int(args.seed) + 77),
            "--pack_side_chains",
            "1",
            "--checkpoint_path_sc",
            str(args.sc_ckpt),
            "--number_of_packs_per_design",
            "1",
        ]
        res_s = subprocess.run(sol_cmd, cwd=str(args.mpnn_dir), text=True, capture_output=True)
        if res_s.returncode != 0:
            raise RuntimeError(f"SolubleMPNN failed:\n{res_s.stdout}\n{res_s.stderr}")
        done_sol.write_text(mg3v2._utc_now() + "\n", encoding="utf-8")

    sol_packed_dir = sol_out / "packed"
    sol_eval_rows: list[dict[str, Any]] = []
    for ppdb_str in sorted(sol_multi.keys()):
        ppdb = Path(ppdb_str)
        bb_id = ppdb.stem.split("_packed_")[0]
        bmeta = bb_by_stem[bb_id]
        sp_pdbs = sorted(sol_packed_dir.glob(f"{ppdb.stem}_packed_*.pdb"))
        for idx_s, spdb in enumerate(sp_pdbs, start=1):
            try:
                sseq = _extract_chain_seq(spdb, chain_id="B")
                pack_rep = mg3v2.evaluate_v2_stage1_packing(spdb, chain_id="B", gal_chain="G")
                sol_eval_rows.append(
                    {
                        "cand_id": f"{ppdb.stem}_sol{idx_s:02d}".replace("_packed_", "_l"),
                        "bb_id": bb_id,
                        "recipe_id": bmeta["recipe_id"],
                        "seq_source": "hybrid_lig_sol_mpnn",
                        "is_rfd4_native": False,
                        "sequence": sseq,
                        "struct_path": str(spdb),
                        **pack_rep,
                    }
                )
            except Exception as exc:
                sol_eval_rows.append(
                    {
                        "cand_id": f"{ppdb.stem}_sol{idx_s:02d}".replace("_packed_", "_l"),
                        "bb_id": bb_id,
                        "recipe_id": bmeta["recipe_id"],
                        "seq_source": "hybrid_lig_sol_mpnn",
                        "is_rfd4_native": False,
                        "sequence": "",
                        "struct_path": str(spdb),
                        "packing_pass": False,
                        "reject_reasons": [f"sol_error:{exc}"],
                    }
                )

    # 4. Select packing-pass monomers (RFD4 native FIRST, deduped by sequence, up to max_per_bb per backbone)
    all_eval = native_rows + lig_eval_rows + sol_eval_rows
    by_bb: dict[str, list[dict[str, Any]]] = {}
    for row in all_eval:
        if row.get("packing_pass"):
            by_bb.setdefault(str(row["bb_id"]), []).append(row)

    selected: list[dict[str, Any]] = []
    seen_seqs: set[str] = set()
    for bb_id in sorted(by_bb.keys()):
        cands = by_bb[bb_id]
        cands.sort(
            key=lambda r: (
                0 if r["is_rfd4_native"] else (1 if r["seq_source"] == "hybrid_lig_sol_mpnn" else 2),
                float(r["exposed_hyd_patch_frac"]),
                -int(r["sheet_to_helix_hyd_contacts"]),
                -float(r["mean_cb_neighbors_core"]),
            )
        )
        kept_bb = 0
        for r in cands:
            seq = str(r["sequence"])
            if not seq or seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            selected.append(r)
            kept_bb += 1
            if kept_bb >= int(args.max_per_bb):
                break

    # 5. Emit Stage 1 Apo Monomer AF3 JSONs (N_MSA=1, pairedMsa="") + +ctl WT Gal3C + -ctl 7A Gal3C
    emitted_jsons: list[str] = []
    for idx_sel, r in enumerate(selected):
        pl = _build_stage1_apo_nmsa1_json(r["cand_id"], r["sequence"], seed=int(args.seed) + idx_sel)
        jp = af3_in_dir / f"{r['cand_id']}_apo.json"
        mg3v2._write_json(jp, pl, indent=0)
        r["af3_json"] = str(jp)
        emitted_jsons.append(str(jp))

    ctls = _build_stage1_controls(args.gal3_msa_json, seed=int(args.seed) + 9000)
    for ctl in ctls:
        jp = af3_in_dir / f"{ctl['cand_id']}.json"
        mg3v2._write_json(jp, ctl["payload"], indent=0)
        emitted_jsons.append(str(jp))

    report = {
        "pipeline": "mini_gal3_v2_stage1_work",
        "generated_utc": mg3v2._utc_now(),
        "run_dir": str(run_dir),
        "n_backbones": len(bb_records),
        "n_native_evaluated": len(native_rows),
        "n_native_packing_pass": sum(1 for r in native_rows if r.get("packing_pass")),
        "n_lig_mpnn_evaluated": len(lig_eval_rows),
        "n_lig_mpnn_packing_pass": sum(1 for r in lig_eval_rows if r.get("packing_pass")),
        "n_hybrid_sol_evaluated": len(sol_eval_rows),
        "n_hybrid_sol_packing_pass": sum(1 for r in sol_eval_rows if r.get("packing_pass")),
        "n_unique_backbones_passing": len(by_bb),
        "n_selected_monomers": len(selected),
        "n_controls": len(ctls),
        "n_af3_jsons_emitted": len(emitted_jsons),
        "selected_monomers": selected,
        "controls": [{k: v for k, v in c.items() if k != "payload"} for c in ctls],
    }
    mg3v2._write_json(s1_dir / "stage1_packing_report.json", report)
    fields = [
        "cand_id", "bb_id", "recipe_id", "seq_source", "is_rfd4_native", "seq_len",
        "n_backing_helices", "designed_ss_frac", "helix_frac_designed", "rg_norm",
        "n_buried_hyd_core", "hyd_core_frac", "sheet_to_helix_hyd_contacts",
        "mean_cb_neighbors_core", "exposed_hyd_patch_frac", "exit_dist_A", "exit_cos_theta",
        "packing_pass",
    ]
    mg3v2._write_tsv(s1_dir / "stage1_selected_monomers.tsv", selected, fields)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("selected_monomers", "controls")
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
