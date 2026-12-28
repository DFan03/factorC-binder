#!/usr/bin/env python3
"""Stage 1 Apo Monomer AF3 Scorer & Stage 2 Full-Binder 3x Apo Trimerization Shard Builder (Mini-Gal3 v2).

Scores completed Stage 1 Apo Monomer AF3 outputs (`s01..s04`, including `+ctl` `ctl_pos_wt_gal3c_apo`
and `-ctl` `ctl_neg_7a_gal3c_apo`) using `run_mini_gal3_v2.py`'s Stage 1 metrics, runs
`argon_audit.py --check-round` when all shards are present, selects up to `<= 12` unique-backbone
passing monomers, fuses each with verified Step-A C3 stalks ONLY (`hbnet_cctri_5h_n18`,
`cctri5h_mcmc1`, `boyken_5izs_5l6hc3_1`) via `AEAAK`, and shards Stage 2 `3x` Apo Trimerization +
`2x` Bare Monomer Homodimer AF3 JSONs into `high`-priority Colab `af3_validate` jobs (`A100 -> L4`).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import colab_pool_manager as cpm  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402

# ---------------------------------------------------------------------------
# Immutable Step-A Verified Stalks, Adapter & Colab Shard Defaults
# ---------------------------------------------------------------------------
DEFAULT_STAGE1_DIR = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot" / "stage1_monomer"
DEFAULT_STAGE2_DIR = REPO_ROOT / "glyco_binders" / "runs" / "mini_gal3_v2_pilot" / "stage2_homotrimer"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
DEFAULT_ARGON_AUDIT = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"

ADAPTER_NAME = "AEAAK"
ADAPTER_SEQ = "AEAAK"

# Step-A verified winning stalks ONLY (GCN4-pII retired after 2x oligomer leak).
STEP_A_VERIFIED_STALKS: tuple[dict[str, Any], ...] = (
    {
        "stalk_id": "hbnet_cctri_5h_n18",
        "sequence": "GEIAAIKQEIAAIKKENAAIKWEIAAIKQEIAAIKQEIAA",
        "length": 40,
        "orientation_class": "PARALLEL_C3",
        "delta_ipsae_3x_minus_2x": 0.56,
    },
    {
        "stalk_id": "cctri5h_mcmc1",
        "sequence": "GEIAAIKQEIAAIKKEIAAIKWEIAAIKQEIAAIKQEIAA",
        "length": 40,
        "orientation_class": "PARALLEL_C3",
        "delta_ipsae_3x_minus_2x": 0.56,
    },
    {
        "stalk_id": "boyken_5izs_5l6hc3_1",
        "sequence": "SEELRAVADLQRLNIELARKLLEAVARLQELNIDLVRKTSELTDEKTIREEIRKVKEESKRIVEEAEEEIRRAKEESRYIADESR",
        "length": 85,
        "orientation_class": "HAIRPIN_C3_PARALLEL",
        "c_term_ring_A": "18.5-19.2",
        "delta_ipsae_3x_minus_2x": 0.56,
    },
)

STAGE2_TRIMER_SEEDS: tuple[int, ...] = (101, 202, 303)
STAGE2_TRIMER_BUCKETS: tuple[int, ...] = (512, 768)
STAGE2_HD2X_SEEDS: tuple[int, ...] = (101, 202)
STAGE2_HD2X_BUCKETS: tuple[int, ...] = (512,)
STAGE2_GPU_WATERFALL: tuple[str, ...] = ("A100", "L4")
STAGE2_PRIORITY = "high"

STAGE1_SCORED_TSV_FIELDS: tuple[str, ...] = (
    "cand_id",
    "bb_id",
    "parent_backbone_id",
    "recipe_id",
    "shard_id",
    "seq_source",
    "is_rfd4_native",
    "is_control",
    "control_role",
    "stage0_pass",
    "stage1_pass",
    "af3_pass",
    "packing_pass",
    "status",
    "seq_len",
    "apo_plddt",
    "designed_plddt",
    "apo_ptm",
    "motif_ca_rmsd",
    "pocket_heavy_rmsd",
    "des_on_froz_rmsd",
    "pae_d2f",
    "n_wt_pocket_matches",
    "n_backing_helices",
    "designed_ss_frac",
    "helix_frac_designed",
    "af3_rg_norm",
    "n_buried_hyd_core",
    "hyd_core_frac",
    "sheet_to_helix_hyd_contacts",
    "mean_cb_neighbors_core",
    "exposed_hyd_patch_frac",
    "exit_dist_A",
    "exit_cos_theta",
    "reject_reasons",
    "sequence",
    "apo_cif",
)


def _utc_now() -> str:
    return mg3v2._utc_now()


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    return mg3v2._write_json(path, payload, indent=indent)


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    return mg3v2._write_tsv(path, rows, fieldnames)


def _extract_chain_seq(cx: structure.ComplexCoords, chain_id: str) -> str:
    ch = cx.all_chains[chain_id]
    return "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)


def _compute_pae_d2f(
    conf: Mapping[str, Any] | None,
    *,
    chain_id: str,
    n_res: int,
    frozen_idx: Sequence[int],
    designed_idx: Sequence[int],
) -> float:
    if not conf or conf.get("pae") is None or not frozen_idx or not designed_idx:
        return 0.0
    pae_mat = np.asarray(conf["pae"], dtype=np.float64)
    if conf.get("token_chain_ids"):
        toks = [k for k, c in enumerate(conf["token_chain_ids"]) if str(c) == chain_id]
    else:
        toks = list(range(min(n_res, pae_mat.shape[0])))
    d_tok = [toks[i] for i in designed_idx if i < len(toks)]
    f_tok = [toks[i] for i in frozen_idx if i < len(toks)]
    if not d_tok or not f_tok:
        return 0.0
    return 0.5 * (
        float(np.mean(pae_mat[np.ix_(d_tok, f_tok)]))
        + float(np.mean(pae_mat[np.ix_(f_tok, d_tok)]))
    )


def _compute_des_on_froz_rmsd(
    apo_cif: Path,
    ref_struct_path: Path | None,
    *,
    apo_chain: str = "A",
    ref_chain: str = "B",
) -> float | None:
    """Compute CA RMSD of designed residues after Kabsch-aligning the frozen S3-S6 motif onto `ref_struct_path`."""
    if ref_struct_path is None or not Path(ref_struct_path).is_file():
        return None
    cx_apo = structure.load_structure(apo_cif, target_chain=apo_chain, binder_chain=apo_chain, glycan_chain_ids=None)
    ch_apo = cx_apo.all_chains.get(apo_chain)
    if ch_apo is None:
        return None
    seq_apo = _extract_chain_seq(cx_apo, apo_chain)
    s36_apo = seq_apo.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
    if s36_apo < 0:
        return None

    cx_ref = structure.load_structure(ref_struct_path, target_chain=ref_chain, binder_chain=ref_chain, glycan_chain_ids=None)
    ch_ref = cx_ref.all_chains.get(ref_chain)
    if ch_ref is None:
        return None
    seq_ref = _extract_chain_seq(cx_ref, ref_chain)
    if len(seq_apo) != len(seq_ref):
        return None
    s36_ref = seq_ref.find(mg3v2.GAL3_V2_WT_C173S_SEQ)
    if s36_ref != s36_apo:
        return None

    frozen_idx = list(range(s36_apo, s36_apo + mg3v2.GAL3_V2_LEN))
    designed_idx = [i for i in range(len(seq_apo)) if i not in set(frozen_idx)]
    if len(frozen_idx) < 3 or not designed_idx:
        return None

    ca_apo = ch_apo.ca_coords()
    ca_ref = ch_ref.ca_coords()
    if len(ca_apo) != len(seq_apo) or len(ca_ref) != len(seq_ref):
        return None
    rot, mc, tc = structure.kabsch_align(ca_apo[frozen_idx], ca_ref[frozen_idx])
    des_aligned = (ca_apo[designed_idx] - mc) @ rot + tc
    return round(float(np.sqrt(np.mean(np.sum((des_aligned - ca_ref[designed_idx]) ** 2, axis=-1)))), 4)


def _evaluate_stage1_control(
    *,
    cand_id: str,
    control_role: str,
    apo_cif: Path,
    apo_summary_json: Path,
    apo_confidences_json: Path,
    chain_id: str = "A",
    pdb_1kjl: Path = mg3v2.DEFAULT_1KJL_PDB,
    apo_gates: Mapping[str, float] = mg3v2.STAGE1_APO_GATES,
) -> dict[str, Any]:
    """Evaluate `+ctl` (`ctl_pos_wt_gal3c_apo`) or `-ctl` (`ctl_neg_7a_gal3c_apo`) without de novo Pro/helix bans."""
    motif = mg3v2.extract_1kjl_v2_motif_and_gal(pdb_1kjl=pdb_1kjl, include_leaving_o1=False)
    cx = structure.load_structure(apo_cif, target_chain=chain_id, binder_chain=chain_id, glycan_chain_ids=None)
    ch = cx.all_chains[chain_id]
    seq = _extract_chain_seq(cx, chain_id)

    s36_idx0 = seq.find("RIALDF")
    if s36_idx0 < 0 or s36_idx0 + mg3v2.GAL3_V2_LEN > ch.n_res:
        raise ValueError(f"{cand_id}: missing S3-S6 anchor in control sequence")

    s36_slice = seq[s36_idx0 : s36_idx0 + mg3v2.GAL3_V2_LEN]
    n_wt_pocket = sum(
        1
        for kjl_resid, exp_aa in mg3v2.GAL3_V2_WT_POCKET_ANCHORS
        if s36_slice[kjl_resid - mg3v2.GAL3_V2_RANGE[0]] == exp_aa
    )

    ca_pred = np.asarray([ch._atom_coord(s36_idx0 + k, "CA") for k in range(mg3v2.GAL3_V2_LEN)], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(ca_pred, motif["ca_xyz"])
    motif_ca_rmsd = float(np.sqrt(np.mean(np.sum(((ca_pred - mc) @ rot + tc - motif["ca_xyz"]) ** 2, axis=-1))))

    ref_by_kjl = {
        int(rnum): {an: np.asarray(xyz, dtype=np.float64) for _el, an, xyz in atoms}
        for rnum, _c, atoms in motif["residues"]
    }
    sq_dists: list[float] = []
    for kjl_resid in mg3v2.GAL3_V2_WT_POCKET_1KJL_RESIDS:
        ri = s36_idx0 + (kjl_resid - mg3v2.GAL3_V2_RANGE[0])
        pred_atoms = {
            str(ch.atom_names[ai]).strip(): (np.asarray(ch.xyz[ai], dtype=np.float64) - mc) @ rot + tc
            for ai in np.nonzero(ch.atom_res == ri)[0]
            if str(ch.elements[ai]).strip().upper() != "H"
        }
        for an, ref_xyz in ref_by_kjl[kjl_resid].items():
            if an in pred_atoms:
                sq_dists.append(float(np.sum((pred_atoms[an] - ref_xyz) ** 2)))
    pocket_heavy_rmsd = float(np.sqrt(np.mean(sq_dists))) if sq_dists else 99.9

    summ = _load_json(apo_summary_json)
    conf = _load_json(apo_confidences_json) if apo_confidences_json.is_file() else None
    apo_ptm = float(summ.get("ptm") or 0.0)
    apo_plddt = float(summ.get("mean_plddt") or 0.0)
    if conf and conf.get("atom_plddts"):
        apo_plddt = float(np.mean(conf["atom_plddts"]))
    if 0.0 < apo_plddt <= 1.0:
        apo_plddt *= 100.0

    frozen_idx = list(range(s36_idx0, s36_idx0 + mg3v2.GAL3_V2_LEN))
    scaffold_idx = [i for i in range(ch.n_res) if i not in set(frozen_idx)]
    pae_d2f = _compute_pae_d2f(conf, chain_id=chain_id, n_res=ch.n_res, frozen_idx=frozen_idx, designed_idx=scaffold_idx)

    reasons: list[str] = []
    if n_wt_pocket < len(mg3v2.GAL3_V2_WT_POCKET_ANCHORS):
        reasons.append(f"wt_pocket_ablated={n_wt_pocket}/{len(mg3v2.GAL3_V2_WT_POCKET_ANCHORS)}")
    if apo_plddt < float(apo_gates["apo_plddt_min"]):
        reasons.append(f"apo_pLDDT={apo_plddt:.2f}<{apo_gates['apo_plddt_min']}")
    if apo_ptm < float(apo_gates["apo_ptm_min"]):
        reasons.append(f"apo_pTM={apo_ptm:.3f}<{apo_gates['apo_ptm_min']}")
    if motif_ca_rmsd > float(apo_gates["motif_ca_rmsd_max_A"]):
        reasons.append(f"motif_ca_rmsd={motif_ca_rmsd:.3f}>{apo_gates['motif_ca_rmsd_max_A']}")
    if pocket_heavy_rmsd > float(apo_gates["pocket_heavy_rmsd_max_A"]):
        reasons.append(f"pocket_heavy_rmsd={pocket_heavy_rmsd:.3f}>{apo_gates['pocket_heavy_rmsd_max_A']}")

    passed = len(reasons) == 0
    return {
        "cand_id": cand_id,
        "bb_id": cand_id,
        "parent_backbone_id": cand_id,
        "recipe_id": f"control_{'pos' if control_role == 'pos_ctl' else 'neg'}",
        "seq_source": "wt_gal3c_control" if control_role == "pos_ctl" else "7a_ablated_control",
        "is_rfd4_native": False,
        "is_control": True,
        "control_role": control_role,
        "stage0_pass": passed,
        "stage1_pass": passed,
        "af3_pass": passed,
        "packing_pass": passed,
        "status": "PASS" if passed else "FAIL",
        "seq_len": ch.n_res,
        "apo_plddt": round(apo_plddt, 2),
        "designed_plddt": round(apo_plddt, 2),
        "apo_ptm": round(apo_ptm, 4),
        "motif_ca_rmsd": round(motif_ca_rmsd, 4),
        "pocket_heavy_rmsd": round(pocket_heavy_rmsd, 4),
        "des_on_froz_rmsd": "NA",
        "pae_d2f": round(pae_d2f, 3),
        "n_wt_pocket_matches": n_wt_pocket,
        "n_backing_helices": "NA",
        "designed_ss_frac": "NA",
        "helix_frac_designed": "NA",
        "af3_rg_norm": "NA",
        "n_buried_hyd_core": "NA",
        "hyd_core_frac": "NA",
        "sheet_to_helix_hyd_contacts": "NA",
        "mean_cb_neighbors_core": "NA",
        "exposed_hyd_patch_frac": "NA",
        "exit_dist_A": "NA",
        "exit_cos_theta": "NA",
        "reject_reasons": "; ".join(reasons),
        "sequence": seq,
        "apo_cif": str(apo_cif),
    }


def _discover_stage1_af3_dirs(
    stage1_dir: Path,
    *,
    shards_manifest_path: Path | None = None,
    af3_out_dir: Path | None = None,
) -> tuple[list[tuple[str, Path]], dict[str, Any]]:
    """Return `[(shard_id, model_dir), ...]` plus shard completeness summary."""
    manifest_p = shards_manifest_path or (stage1_dir / "stage1_colab_shards_manifest.json")
    out_root = af3_out_dir or (stage1_dir / "af3_out_colab")

    expected_shards: list[dict[str, Any]] = []
    if manifest_p.is_file():
        mdata = _load_json(manifest_p)
        expected_shards = list(mdata.get("shards") or [])

    discovered: list[tuple[str, Path]] = []
    shard_status: list[dict[str, Any]] = []

    if expected_shards:
        for sh in expected_shards:
            jid = str(sh["job_id"])
            val_dir = Path(sh.get("output_dir") or (out_root / jid)) / "val_af3"
            if not val_dir.is_dir() and (out_root / jid / "val_af3").is_dir():
                val_dir = out_root / jid / "val_af3"
            found_dirs: list[Path] = []
            if val_dir.is_dir():
                for cand_dir in sorted(p for p in val_dir.iterdir() if p.is_dir()):
                    rn = cand_dir.name
                    if (
                        (cand_dir / f"{rn}_model.cif").is_file()
                        and (cand_dir / f"{rn}_summary_confidences.json").is_file()
                        and (cand_dir / f"{rn}_confidences.json").is_file()
                    ):
                        found_dirs.append(cand_dir)
                        discovered.append((jid, cand_dir))
            n_exp = int(sh.get("n_inputs", len(found_dirs)))
            complete = len(found_dirs) >= n_exp and n_exp > 0
            shard_status.append(
                {
                    "shard_id": jid,
                    "n_expected": n_exp,
                    "n_found": len(found_dirs),
                    "complete": complete,
                }
            )
    elif out_root.is_dir():
        for sh_dir in sorted(p for p in out_root.iterdir() if p.is_dir()):
            val_dir = sh_dir / "val_af3"
            if not val_dir.is_dir():
                continue
            found_dirs = []
            for cand_dir in sorted(p for p in val_dir.iterdir() if p.is_dir()):
                rn = cand_dir.name
                if (
                    (cand_dir / f"{rn}_model.cif").is_file()
                    and (cand_dir / f"{rn}_summary_confidences.json").is_file()
                    and (cand_dir / f"{rn}_confidences.json").is_file()
                ):
                    found_dirs.append(cand_dir)
                    discovered.append((sh_dir.name, cand_dir))
            shard_status.append(
                {
                    "shard_id": sh_dir.name,
                    "n_expected": len(found_dirs),
                    "n_found": len(found_dirs),
                    "complete": len(found_dirs) > 0,
                }
            )

    all_complete = bool(shard_status) and all(s["complete"] for s in shard_status)
    return discovered, {
        "n_expected_shards": len(shard_status),
        "n_complete_shards": sum(1 for s in shard_status if s["complete"]),
        "all_shards_complete": all_complete,
        "shards": shard_status,
    }


def _resolve_packing_meta(stage1_dir: Path) -> dict[str, dict[str, Any]]:
    pack_p = stage1_dir / "stage1_packing_report.json"
    if not pack_p.is_file():
        return {}
    pdata = _load_json(pack_p)
    by_id: dict[str, dict[str, Any]] = {}
    for item in pdata.get("selected_monomers", []):
        cid = str(item.get("cand_id") or "")
        if cid:
            by_id[cid] = dict(item)
    return by_id


def _infer_bb_and_recipe(cand_id: str, meta: Mapping[str, Any] | None) -> tuple[str, str, str, bool]:
    if meta:
        bb_id = str(meta.get("bb_id") or "")
        recipe_id = str(meta.get("recipe_id") or "")
        seq_source = str(meta.get("seq_source") or "")
        is_nat = bool(meta.get("is_rfd4_native", False))
        if bb_id and recipe_id:
            return bb_id, recipe_id, seq_source, is_nat

    is_nat = cand_id.endswith("_nat")
    seq_source = "rfd4_native" if is_nat else "hybrid_lig_sol_mpnn"
    recipe_id = "v2_split_nc_3h" if cand_id.startswith("v2_split_nc_3h") else "v2_cterm_3h"
    bb_id = cand_id
    if is_nat:
        bb_id = cand_id[:-4]
    elif "_l" in cand_id:
        bb_id = cand_id.split("_l", 1)[0]
    return bb_id, recipe_id, seq_source, is_nat


def score_stage1_apo_outputs(
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
    *,
    shards_manifest_path: Path | None = None,
    af3_out_dir: Path | None = None,
    ref_dir: Path | None = None,
    out_tsv: Path | None = None,
    pdb_1kjl: Path = mg3v2.DEFAULT_1KJL_PDB,
) -> dict[str, Any]:
    """Score all available Stage 1 Apo Monomer AF3 predictions and write `stage1_apo_scored.tsv`."""
    stage1_dir = Path(stage1_dir)
    out_tsv_path = Path(out_tsv) if out_tsv is not None else (stage1_dir / "stage1_apo_scored.tsv")
    meta_by_id = _resolve_packing_meta(stage1_dir)
    discovered, shard_summary = _discover_stage1_af3_dirs(
        stage1_dir,
        shards_manifest_path=shards_manifest_path,
        af3_out_dir=af3_out_dir,
    )

    rows: list[dict[str, Any]] = []
    for shard_id, cand_dir in discovered:
        run_name = cand_dir.name
        apo_cif = cand_dir / f"{run_name}_model.cif"
        apo_sum = cand_dir / f"{run_name}_summary_confidences.json"
        apo_conf = cand_dir / f"{run_name}_confidences.json"

        if run_name == "ctl_pos_wt_gal3c_apo":
            row = _evaluate_stage1_control(
                cand_id=run_name,
                control_role="pos_ctl",
                apo_cif=apo_cif,
                apo_summary_json=apo_sum,
                apo_confidences_json=apo_conf,
                pdb_1kjl=pdb_1kjl,
            )
            row["shard_id"] = shard_id
            rows.append(row)
            continue

        if run_name == "ctl_neg_7a_gal3c_apo":
            row = _evaluate_stage1_control(
                cand_id=run_name,
                control_role="neg_ctl",
                apo_cif=apo_cif,
                apo_summary_json=apo_sum,
                apo_confidences_json=apo_conf,
                pdb_1kjl=pdb_1kjl,
            )
            row["shard_id"] = shard_id
            rows.append(row)
            continue

        cand_id = run_name[:-4] if run_name.endswith("_apo") else run_name
        meta = meta_by_id.get(cand_id)
        bb_id, recipe_id, seq_source, is_nat = _infer_bb_and_recipe(cand_id, meta)

        ev = mg3v2.evaluate_v2_stage1_monomer(
            cand_id=cand_id,
            apo_cif=apo_cif,
            apo_summary_json=apo_sum,
            apo_confidences_json=apo_conf,
            chain_id="A",
            pdb_1kjl=pdb_1kjl,
        )
        cx = structure.load_structure(apo_cif, target_chain="A", binder_chain="A", glycan_chain_ids=None)
        seq = _extract_chain_seq(cx, "A")

        ref_path: Path | None = None
        if meta and meta.get("struct_path"):
            cand_ref = Path(str(meta["struct_path"]))
            if cand_ref.is_file():
                ref_path = cand_ref
            elif ref_dir is not None:
                alt = Path(ref_dir) / cand_ref.name
                if alt.is_file():
                    ref_path = alt
        des_on_froz = _compute_des_on_froz_rmsd(apo_cif, ref_path, apo_chain="A", ref_chain="B")

        passed = bool(ev["stage1_pass"])
        rows.append(
            {
                "cand_id": cand_id,
                "bb_id": bb_id,
                "parent_backbone_id": bb_id,
                "recipe_id": recipe_id,
                "shard_id": shard_id,
                "seq_source": seq_source,
                "is_rfd4_native": is_nat,
                "is_control": False,
                "control_role": "",
                "stage0_pass": passed,
                "stage1_pass": passed,
                "af3_pass": bool(ev["af3_pass"]),
                "packing_pass": bool(ev["packing_pass"]),
                "status": "PASS" if passed else "FAIL",
                "seq_len": ev["seq_len"],
                "apo_plddt": ev["apo_pLDDT"],
                "designed_plddt": ev["designed_pLDDT"],
                "apo_ptm": ev["apo_pTM"],
                "motif_ca_rmsd": ev["motif_ca_rmsd_A"],
                "pocket_heavy_rmsd": ev["pocket_heavy_rmsd_A"],
                "des_on_froz_rmsd": des_on_froz if des_on_froz is not None else "NA",
                "pae_d2f": ev["pae_designed_to_motif_A"],
                "n_wt_pocket_matches": len(mg3v2.GAL3_V2_WT_POCKET_ANCHORS),
                "n_backing_helices": ev["n_backing_helices"],
                "designed_ss_frac": ev["designed_ss_frac"],
                "helix_frac_designed": ev["helix_frac_designed"],
                "af3_rg_norm": ev["rg_norm"],
                "n_buried_hyd_core": ev["n_buried_hyd_core"],
                "hyd_core_frac": ev["hyd_core_frac"],
                "sheet_to_helix_hyd_contacts": ev["sheet_to_helix_hyd_contacts"],
                "mean_cb_neighbors_core": ev["mean_cb_neighbors_core"],
                "exposed_hyd_patch_frac": ev["exposed_hyd_patch_frac"],
                "exit_dist_A": ev["exit_dist_A"],
                "exit_cos_theta": ev["exit_cos_theta"],
                "reject_reasons": "; ".join(ev["reject_reasons"]),
                "sequence": seq,
                "apo_cif": str(apo_cif),
            }
        )

    rows.sort(
        key=lambda r: (
            1 if r["is_control"] else 0,
            0 if r["stage1_pass"] else 1,
            float(r["motif_ca_rmsd"]) if r["motif_ca_rmsd"] != "NA" else 99.0,
            float(r["pocket_heavy_rmsd"]) if r["pocket_heavy_rmsd"] != "NA" else 99.0,
            -float(r["apo_plddt"]) if r["apo_plddt"] != "NA" else 0.0,
            str(r["cand_id"]),
        )
    )
    _write_tsv(out_tsv_path, rows, STAGE1_SCORED_TSV_FIELDS)

    design_rows = [r for r in rows if not r["is_control"]]
    passing_designs = [r for r in design_rows if r["stage1_pass"]]
    af3_passing_designs = [r for r in design_rows if r["af3_pass"]]
    unique_pass_bbs = sorted({str(r["bb_id"]) for r in passing_designs})

    per_shard_counts: dict[str, dict[str, int]] = {}
    for r in rows:
        sid = str(r["shard_id"])
        st = per_shard_counts.setdefault(sid, {"n_scored": 0, "n_designs": 0, "n_stage1_pass": 0, "n_af3_pass": 0})
        st["n_scored"] += 1
        if not r["is_control"]:
            st["n_designs"] += 1
            if r["stage1_pass"]:
                st["n_stage1_pass"] += 1
            if r["af3_pass"]:
                st["n_af3_pass"] += 1

    pos_rows = [r for r in rows if r["control_role"] == "pos_ctl"]
    neg_rows = [r for r in rows if r["control_role"] == "neg_ctl"]

    report = {
        "scored_utc": _utc_now(),
        "stage1_dir": str(stage1_dir),
        "out_tsv": str(out_tsv_path),
        "shard_summary": shard_summary,
        "n_total_scored": len(rows),
        "n_designs_scored": len(design_rows),
        "n_stage1_pass": len(passing_designs),
        "n_af3_pass": len(af3_passing_designs),
        "n_unique_backbones_pass": len(unique_pass_bbs),
        "unique_pass_backbones": unique_pass_bbs,
        "pos_ctl": [
            {
                "cand_id": r["cand_id"],
                "shard_id": r["shard_id"],
                "status": r["status"],
                "apo_plddt": r["apo_plddt"],
                "apo_ptm": r["apo_ptm"],
                "motif_ca_rmsd": r["motif_ca_rmsd"],
                "pocket_heavy_rmsd": r["pocket_heavy_rmsd"],
            }
            for r in pos_rows
        ],
        "neg_ctl": [
            {
                "cand_id": r["cand_id"],
                "shard_id": r["shard_id"],
                "status": r["status"],
                "apo_plddt": r["apo_plddt"],
                "apo_ptm": r["apo_ptm"],
                "motif_ca_rmsd": r["motif_ca_rmsd"],
                "pocket_heavy_rmsd": r["pocket_heavy_rmsd"],
                "n_wt_pocket_matches": r["n_wt_pocket_matches"],
            }
            for r in neg_rows
        ],
        "per_shard_counts": per_shard_counts,
        "rows": rows,
    }
    _write_json(stage1_dir / "stage1_apo_report.json", report)
    return report


def run_argon_check_round(
    tsv_path: Path,
    *,
    argon_audit_script: Path = DEFAULT_ARGON_AUDIT,
    json_out: Path | None = None,
) -> dict[str, Any]:
    """Run `argon_audit.py --check-round <tsv_path> --json` and return parsed verdict + exit code."""
    cmd = [sys.executable, str(argon_audit_script), "--check-round", str(tsv_path), "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    payload: dict[str, Any] = {}
    if proc.stdout.strip():
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            payload = {"raw_stdout": proc.stdout}
    result = {
        "returncode": int(proc.returncode),
        "verdict": payload.get("verdict", "UNKNOWN"),
        "payload": payload,
        "stderr": proc.stderr.strip(),
    }
    if json_out is not None:
        _write_json(json_out, result)
    return result


def select_top_stage1_monomers(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_backbones: int = 12,
) -> list[dict[str, Any]]:
    """Select top Stage-1 passing monomers deduplicated by backbone (`<= max_backbones`)."""
    passing = [dict(r) for r in rows if bool(r.get("stage1_pass")) and not bool(r.get("is_control"))]
    passing.sort(
        key=lambda r: (
            float(r.get("motif_ca_rmsd") or 99.0) + float(r.get("pocket_heavy_rmsd") or 99.0)
            + 0.2 * float(r.get("pae_d2f") or 99.0),
            -float(r.get("apo_plddt") or 0.0),
            str(r.get("cand_id") or ""),
        )
    )
    selected: list[dict[str, Any]] = []
    seen_bbs: set[str] = set()
    for r in passing:
        bb_id = str(r.get("bb_id") or r.get("cand_id"))
        if bb_id in seen_bbs:
            continue
        seen_bbs.add(bb_id)
        selected.append(r)
        if len(selected) >= int(max_backbones):
            break
    return selected


def _build_nmsa1_homomer_af3_json(
    *,
    name: str,
    sequence: str,
    n_copies: int,
    seed: int,
) -> dict[str, Any]:
    """Build `N_MSA=1, pairedMsa=""` homomeric AF3 JSON (`2x` or `3x`)."""
    cids = ("A", "B", "C")[: int(n_copies)]
    if len(cids) != int(n_copies):
        raise ValueError(f"Unsupported n_copies={n_copies}")
    seq = str(sequence).strip().upper()
    return {
        "name": name,
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": cid,
                    "sequence": seq,
                    "unpairedMsa": f">{cid}\n{seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
            for cid in cids
        ],
    }


def _chunk_list(items: Sequence[Any], chunk_size: int) -> list[list[Any]]:
    size = max(1, int(chunk_size))
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def build_stage2_trimer_and_hd_shards(
    selected_monomers: Sequence[Mapping[str, Any]],
    *,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    stalks: Sequence[Mapping[str, Any]] = STEP_A_VERIFIED_STALKS,
    adapter_seq: str = ADAPTER_SEQ,
    trimer_seeds: Sequence[int] = STAGE2_TRIMER_SEEDS,
    hd_seeds: Sequence[int] = STAGE2_HD2X_SEEDS,
    shard_size_trimer: int = 18,
    shard_size_hd: int = 24,
    enqueue: bool = False,
) -> dict[str, Any]:
    """Fuse top monomers with verified Step-A stalks via `AEAAK`, build `3x` + `2x` AF3 JSONs, and shard for Colab."""
    stage2_dir = Path(stage2_dir)
    stage2_dir.mkdir(parents=True, exist_ok=True)
    for st in stalks:
        sid = str(st["stalk_id"]).lower()
        if "gcn4" in sid:
            raise ValueError(f"Retired stalk forbidden in Stage 2: {st['stalk_id']}")

    trimer_all_dir = stage2_dir / "af3_apo3x_inputs"
    hd_all_dir = stage2_dir / "af3_hd2x_inputs"
    shards_root = stage2_dir / "af3_shards"
    specs_dir = stage2_dir / "stage2_colab_queue_specs"
    out_colab_root = stage2_dir / "af3_out_colab"
    for d in (trimer_all_dir, hd_all_dir, shards_root, specs_dir, out_colab_root):
        d.mkdir(parents=True, exist_ok=True)

    ad_seq = str(adapter_seq).strip().upper()
    if any(ch in ad_seq for ch in ("C", "P")) or mg3v2.SEQUON_RE.search(ad_seq):
        raise ValueError(f"Adapter sequence failed hygiene: {ad_seq}")

    hd_entries: list[dict[str, Any]] = []
    trimer_entries: list[dict[str, Any]] = []
    construct_records: list[dict[str, Any]] = []

    for m in selected_monomers:
        mon_id = str(m["cand_id"])
        mon_seq = str(m["sequence"]).strip().upper()
        mg3v2.verify_v2_wt_motif_in_seq(mon_seq, label=f"{mon_id}_monomer")

        for s in hd_seeds:
            jname = f"{mon_id}_hd2x_s{int(s)}"
            payload = _build_nmsa1_homomer_af3_json(name=jname, sequence=mon_seq, n_copies=2, seed=int(s))
            jp = hd_all_dir / f"{jname}.json"
            _write_json(jp, payload, indent=0)
            hd_entries.append({"json_path": jp, "name": jname, "tokens": 2 * len(mon_seq)})

        for st in stalks:
            stalk_id = str(st["stalk_id"])
            stalk_seq = str(st["sequence"]).strip().upper()
            sub_seq = mon_seq + ad_seq + stalk_seq
            vid = f"{mon_id}_{ad_seq.lower()}_{stalk_id}"
            mg3v2.verify_v2_wt_motif_in_seq(sub_seq, label=vid)
            cc_start = len(mon_seq) + len(ad_seq)
            construct_records.append(
                {
                    "cand_id": vid,
                    "monomer_id": mon_id,
                    "bb_id": str(m.get("bb_id") or ""),
                    "stalk_id": stalk_id,
                    "stalk_orientation": str(st.get("orientation_class") or "PARALLEL_C3"),
                    "adapter_seq": ad_seq,
                    "monomer_len": len(mon_seq),
                    "cc_start_idx0": cc_start,
                    "cc_len": len(stalk_seq),
                    "subunit_len": len(sub_seq),
                    "tokens_3x": 3 * len(sub_seq),
                    "subunit_seq": sub_seq,
                }
            )
            for s in trimer_seeds:
                jname = f"{vid}_apo3x_s{int(s)}"
                payload = _build_nmsa1_homomer_af3_json(name=jname, sequence=sub_seq, n_copies=3, seed=int(s))
                jp = trimer_all_dir / f"{jname}.json"
                _write_json(jp, payload, indent=0)
                trimer_entries.append({"json_path": jp, "name": jname, "tokens": 3 * len(sub_seq)})

    shards_meta: list[dict[str, Any]] = []

    def _emit_shard_group(entries: Sequence[Mapping[str, Any]], *, prefix: str, req_buckets: Sequence[int], chunk_sz: int) -> None:
        for idx, chunk in enumerate(_chunk_list(entries, chunk_sz), start=1):
            job_id = f"{prefix}_s{idx:02d}"
            shard_in = shards_root / job_id
            shard_in.mkdir(parents=True, exist_ok=True)
            for old in shard_in.glob("*.json"):
                old.unlink()
            for item in chunk:
                src = Path(item["json_path"])
                shutil.copy2(src, shard_in / src.name)

            shard_out = out_colab_root / job_id
            spec = cpm.build_job_spec(
                job_id=job_id,
                job_type="af3_validate",
                priority=STAGE2_PRIORITY,
                gpu_waterfall=STAGE2_GPU_WATERFALL,
                input_dir=shard_in,
                output_dir=shard_out,
                buckets=list(req_buckets),
            )
            spec_p = _write_json(specs_dir / f"{job_id}.json", spec)
            pending_p: Path | None = None
            if enqueue:
                pending_p = cpm.enqueue_job(queue_dir, spec, overwrite=True)

            shards_meta.append(
                {
                    "job_id": job_id,
                    "kind": "homodimer_2x" if "hd2x" in prefix else "homotrimer_3x",
                    "n_inputs": spec["n_inputs"],
                    "max_tokens": spec["max_tokens"],
                    "buckets": spec["buckets"],
                    "gpu_waterfall": spec["gpu_waterfall"],
                    "priority": spec["priority"],
                    "input_dir": str(shard_in),
                    "output_dir": str(shard_out),
                    "queue_spec_json": str(spec_p),
                    "pending_json": str(pending_p) if pending_p is not None else None,
                    "enqueued": pending_p is not None,
                }
            )

    if hd_entries:
        _emit_shard_group(
            hd_entries,
            prefix="mg3v2_pilot_stage2_hd2x",
            req_buckets=STAGE2_HD2X_BUCKETS,
            chunk_sz=shard_size_hd,
        )
    if trimer_entries:
        _emit_shard_group(
            trimer_entries,
            prefix="mg3v2_pilot_stage2_3x",
            req_buckets=STAGE2_TRIMER_BUCKETS,
            chunk_sz=shard_size_trimer,
        )

    manifest = {
        "pipeline": "mini_gal3_v2_pilot",
        "stage": "stage2_homotrimer_apo",
        "generated_utc": _utc_now(),
        "adapter": ad_seq,
        "stalks": [str(st["stalk_id"]) for st in stalks],
        "n_selected_monomers": len(selected_monomers),
        "n_constructs_3x": len(construct_records),
        "n_hd2x_jsons": len(hd_entries),
        "n_trimer3x_jsons": len(trimer_entries),
        "n_total_jsons": len(hd_entries) + len(trimer_entries),
        "n_shards": len(shards_meta),
        "enqueued_to_pending": bool(enqueue and shards_meta),
        "selected_monomers": [
            {
                "cand_id": str(m["cand_id"]),
                "bb_id": str(m.get("bb_id") or ""),
                "recipe_id": str(m.get("recipe_id") or ""),
                "apo_plddt": m.get("apo_plddt"),
                "apo_ptm": m.get("apo_ptm"),
                "motif_ca_rmsd": m.get("motif_ca_rmsd"),
                "pocket_heavy_rmsd": m.get("pocket_heavy_rmsd"),
                "pae_d2f": m.get("pae_d2f"),
            }
            for m in selected_monomers
        ],
        "constructs": construct_records,
        "shards": shards_meta,
    }
    manifest_p = _write_json(stage2_dir / "stage2_colab_shards_manifest.json", manifest)
    manifest["manifest_json"] = str(manifest_p)
    return manifest


def run_stage1_to_stage2(
    *,
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
    stage2_dir: Path = DEFAULT_STAGE2_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    shards_manifest_path: Path | None = None,
    af3_out_dir: Path | None = None,
    ref_dir: Path | None = None,
    out_tsv: Path | None = None,
    max_backbones: int = 12,
    score_only: bool = False,
    enqueue: bool = False,
    argon_audit_script: Path = DEFAULT_ARGON_AUDIT,
    pdb_1kjl: Path = mg3v2.DEFAULT_1KJL_PDB,
) -> dict[str, Any]:
    """Execute Stage 1 Apo scoring, conditional Argon check, and Stage 2 Colab shard generation."""
    s1_rep = score_stage1_apo_outputs(
        stage1_dir=stage1_dir,
        shards_manifest_path=shards_manifest_path,
        af3_out_dir=af3_out_dir,
        ref_dir=ref_dir,
        out_tsv=out_tsv,
        pdb_1kjl=pdb_1kjl,
    )

    all_complete = bool(s1_rep["shard_summary"]["all_shards_complete"])
    has_both_ctls = bool(s1_rep["pos_ctl"]) and bool(s1_rep["neg_ctl"])
    argon_res: dict[str, Any] | None = None
    if all_complete or has_both_ctls:
        argon_res = run_argon_check_round(
            Path(s1_rep["out_tsv"]),
            argon_audit_script=argon_audit_script,
            json_out=Path(stage1_dir) / "logs" / "argon_stage1_apo_audit.json",
        )

    stage2_manifest: dict[str, Any] | None = None
    if not score_only:
        selected = select_top_stage1_monomers(s1_rep["rows"], max_backbones=max_backbones)
        allow_enqueue = bool(
            enqueue
            and all_complete
            and argon_res is not None
            and int(argon_res["returncode"]) == 0
            and len(selected) > 0
        )
        stage2_manifest = build_stage2_trimer_and_hd_shards(
            selected,
            stage2_dir=stage2_dir,
            queue_dir=queue_dir,
            enqueue=allow_enqueue,
        )

    return {
        "stage1_report": s1_rep,
        "argon_audit": argon_res,
        "stage2_manifest": stage2_manifest,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Stage 1 Apo Monomers & build Stage 2 3x Homotrimer Colab shards.")
    ap.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1_DIR)
    ap.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--shards-manifest", type=Path, default=None)
    ap.add_argument("--af3-out-dir", type=Path, default=None)
    ap.add_argument("--ref-dir", type=Path, default=None)
    ap.add_argument("--out-tsv", type=Path, default=None)
    ap.add_argument("--max-backbones", type=int, default=12)
    ap.add_argument("--score-only", action="store_true", help="Score available Stage 1 shards only; do not stage/enqueue Stage 2.")
    ap.add_argument("--enqueue", action="store_true", help="Enqueue Stage 2 shards into pool_queue/pending/ if all Stage 1 shards complete and Argon ACCEPTED.")
    ap.add_argument("--pdb-1kjl", type=Path, default=mg3v2.DEFAULT_1KJL_PDB)
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = run_stage1_to_stage2(
        stage1_dir=args.stage1_dir,
        stage2_dir=args.stage2_dir,
        queue_dir=args.queue_dir,
        shards_manifest_path=args.shards_manifest,
        af3_out_dir=args.af3_out_dir,
        ref_dir=args.ref_dir,
        out_tsv=args.out_tsv,
        max_backbones=args.max_backbones,
        score_only=args.score_only,
        enqueue=args.enqueue,
        pdb_1kjl=args.pdb_1kjl,
    )
    s1 = res["stage1_report"]
    print(
        f"Stage 1 scored: {s1['n_total_scored']} total ({s1['n_designs_scored']} designs), "
        f"stage1_pass={s1['n_stage1_pass']} (unique_bb={s1['n_unique_backbones_pass']}), "
        f"af3_pass={s1['n_af3_pass']}, shards_complete={s1['shard_summary']['n_complete_shards']}/{s1['shard_summary']['n_expected_shards']}"
    )
    for sid, st in sorted(s1["per_shard_counts"].items()):
        print(f"  {sid}: scored={st['n_scored']} designs={st['n_designs']} stage1_pass={st['n_stage1_pass']} af3_pass={st['n_af3_pass']}")
    if s1["pos_ctl"]:
        print(f"  +ctl: {s1['pos_ctl']}")
    if s1["neg_ctl"]:
        print(f"  -ctl: {s1['neg_ctl']}")
    if res["argon_audit"] is not None:
        print(f"Argon --check-round: verdict={res['argon_audit']['verdict']} rc={res['argon_audit']['returncode']}")
    if res["stage2_manifest"] is not None:
        s2 = res["stage2_manifest"]
        print(
            f"Stage 2 staged: {s2['n_selected_monomers']} monomers -> {s2['n_constructs_3x']} 3x constructs, "
            f"{s2['n_total_jsons']} JSONs across {s2['n_shards']} shards, enqueued={s2['enqueued_to_pending']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
