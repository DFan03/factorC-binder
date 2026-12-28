#!/usr/bin/env python3
"""Wave 10 Overnight Production & Colab Scorer (Stages S0, S1, S2, S3).

Keeps the `work` A100-80GB occupied in parallel with the Colab L4 swarm and orchestrates:
  - Stage S0 (starts immediately while Colab generates):
      1. 3-seed AF3 + 25-step Hot-JAX `af3_hall` multi-state specificity polish on Wave-10 dry-run M1 leads
         (`[+Opt1B_fork, -LacNAc-Man, -Man3]` / `[+Opt1A_LacNAc, -GlcNAc-Man, -Man3]`,
          0 Cys / 0 Pro / 0 sequon, preserving reducing-end `Man C1 RASA >= 0.40` & `arm2 A3G3F` 0-clash graft).
      2. `WT_LECTIN-Gal3C-C173S` (`PDB 9GF1`, `LGALS3 113-250`, 138 aa, 0 Cys, Proline waiver approved)
         + pocket-dead `WT_LECTIN-Gal3C-C173S-R186S` (`-ctl`) against `LacNAc-Man`, `A3G3F`, and `arm2_a3g3f`.
  - Stage S1 (streams Colab M1 shards once `m1_colab_merged.tsv` lands on `work`):
      - Top `<= 120` diverse-backbone (`distinct parent_backbone_id`) clean `0/0/0` + `graft_pass=1`
        -> Hot-JAX AF3 multi-state specificity screen -> 3-seed AF3 + 25-step polish on top `<= 8` champions.
  - Stage S2 (streams Colab M2 shards once `m2_colab_merged.tsv` lands on `work`, CPU/GPU overlapped):
      - CPU `ReGlyco v0.2.3` offline (`N624 A3G3F >= 0.80` & `N523 A3G3F >= 0.90`) on `arm2`-aligned poses.
      - GPU AF3 on `Sushi4`, `arm2`, and `homodimer` (`ipTM >= 0.78`, `ipSAE >= 0.45`, `RMSD <= 2.0 A`,
        `homodimer_ipTM < 0.25`) for top `<= 40` diverse M2 designs -> top `<= 4` distinct WT M2 parents.
      - Top-down 5-rung attenuation ladder (`StaB-ddG` + `ThermoMPNN-D` fold gate + `tmol 0.2.0` + AF3 pose check).
  - Stage S3 (Ternary Single-Chain Heterobivalent Fusion Verification):
      - Directed `6-aa` (`GGGSGS`) and `10-aa` (`GGGGSGGGGS`) fusions combining top M1 winners AND
        `WT_LECTIN-Gal3C-C173S` with calibrated `R2`/`R3` M2 parents + matched `-ctl`s.
      - AF3 apo non-collapse (`<= 10` intra-domain contacts), 3-seed intact `arm2_dual(N523+A3G3F, N624+A3G3F)`
        competition (`M2` on `Sushi4`, `M1` on `N624-A3G3F`, `0` on `N523-A3G3F`), `994-aa full_bare` `0/0` clash
        + `His6` tag check, and bare `arm2` cross-check.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
COLAB_DIR = DESIGN_DIR.parent / "colab"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_common as cc  # noqa: E402
import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave8 as w8  # noqa: E402
import n624_wave9_dual_competition as w9  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
from af3_hall import config as hall_cfg  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import proposals as hall_prop  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402
from af3_hall import structure as hall_struct  # noqa: E402

LOG = logging.getLogger("n624_wave10_colab_scorer")

# ---------------- Constants & Reference Controls ----------------
# Human Gal-3C C173S (PDB 9GF1, LGALS3 113-250, 138 aa, 0 Cys; Proline waiver approved for WT_LECTIN-*)
# 0-based index 60 = S (C173S, 113+60=173), 0-based index 73 = R (R186 in WGREER motif, 113+73=186).
GAL3C_C173S_SEQ = (
    "LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFENENNRRVIV"
    "SNTKLDNNWGREERQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEIS"
    "KLGISGDIDLTSASYTMI"
)
GAL3C_C173S_R186S_SEQ = GAL3C_C173S_SEQ[:73] + "S" + GAL3C_C173S_SEQ[74:]

DEFAULT_DRYRUN_M1_LEADS: tuple[str, ...] = (
    "m1_arm1a_opt1b_09_lmpnn1",
    "m1_arm1b_opt1b_07_self",
    "m1_arm1b_opt1a_01_lmpnn1",
    "m1_arm1a_opt1a_01_lmpnn2",
    "m1_arm1a_opt1a_02_lmpnn1",
)

LINKER_SPECS: tuple[tuple[str, str], ...] = (
    ("L6_GGGSGS", "GGGSGS"),
    ("L10_GGGGS2", "GGGGSGGGGS"),
)
ADAPTIVE_LINKER_TIGHT: tuple[tuple[str, str], ...] = (
    ("L6_GGGSGS", "GGGSGS"),
    ("L8_GGGSGGGS", "GGGSGGGS"),
)
ADAPTIVE_LINKER_SHORT: tuple[tuple[str, str], ...] = (
    ("L6_GGGSGS", "GGGSGS"),
    ("L10_GGGGS2", "GGGGSGGGGS"),
)
ADAPTIVE_LINKER_LONG: tuple[tuple[str, str], ...] = (
    ("L10_GGGGS2", "GGGGSGGGGS"),
    ("L14_GGGGS2GGGS", "GGGGSGGGGSGGGS"),
)
CLOSED_LOOP_LINKERS: dict[int, tuple[str, str]] = {
    4: ("L4_GGSG", "GGSG"),
    6: ("L6_GGGSGS", "GGGSGS"),
    8: ("L8_GGGSGGGS", "GGGSGGGS"),
    10: ("L10_GGGGS2", "GGGGSGGGGS"),
    12: ("L12_GGGGS2GS", "GGGGSGGGSGGS"),
    14: ("L14_GGGGS2GGGS", "GGGGSGGGGSGGGS"),
    16: ("L16_GGGGS3S", "GGGGSGGGGSGGGSGS"),
}
HIS6_TAG_SEQ = "HHHHHH"

DEFAULT_DRYRUN_DIR = str(REPO_ROOT / "glyco_binders" / "results" / "wave10_multivalent_dryrun")
DEFAULT_SERVER_DRYRUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_dryrun"
DEFAULT_COLAB_M1_DIR = "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_colab_m1"
DEFAULT_COLAB_M2_DIR = "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_colab_m2"
DEFAULT_PROD_DIR = "<DATA_ROOT>/pd/runs/2026-11-26_n624_wave10_prod"
DEFAULT_M1_V3_TSV = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_m1v3_pilot/m1v2_polished_3seed_ntf2.tsv"

PROD_AF3_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024)


def _as_int(v: Any, default: int = 0) -> int:
    if v in (None, ""):
        return default
    return int(float(v))


def _as_float(v: Any, default: float = 0.0) -> float:
    if v in (None, ""):
        return default
    return float(v)


def _extract_chain_seq_from_atoms(atoms: Sequence[Mapping[str, Any]], chain_id: str) -> str:
    res_map: dict[int, str] = {}
    for a in atoms:
        if str(a.get("chain")) == chain_id and str(a.get("group") or "ATOM") == "ATOM":
            rn = int(a["resnum"])
            if rn not in res_map:
                res_map[rn] = hall_cfg.AA3_TO_1.get(str(a["comp"]).upper(), "X")
    return "".join(res_map[r] for r in sorted(res_map))


def _resolve_colab_pdb(row: Mapping[str, Any], colab_dir: Path) -> Path | None:
    """Resolve `struct_pdb` or `rel_pdb_path` across local/Colab/server paths cleanly."""
    for key in ("struct_pdb", "complex_pdb"):
        raw = str(row.get(key) or "").strip()
        if raw and Path(raw).exists():
            return Path(raw)
    rel = str(row.get("rel_pdb_path") or "").strip()
    if rel:
        cand = colab_dir / rel
        if cand.exists():
            return cand
        sess = str(row.get("session") or row.get("shard") or "").strip()
        if sess and (colab_dir / sess / rel).exists():
            return colab_dir / sess / rel
    did = str(row.get("design_id") or "").strip()
    if did:
        cand = colab_dir / "passing_pdbs" / f"{did}.pdb"
        if cand.exists():
            return cand
    return None


def load_colab_merged_or_shards(
    colab_dir: Path,
    merged_name: str,
    shard_glob: str,
) -> list[dict[str, str]]:
    """Load `<colab_dir>/<merged_name>` if present/non-empty, else merge shard TSVs."""
    merged_p = colab_dir / merged_name
    if merged_p.exists() and merged_p.stat().st_size > 0:
        rows = gb.read_tsv(merged_p)
        if rows:
            return rows
    merged: list[dict[str, str]] = []
    for sp in sorted(colab_dir.glob(shard_glob)):
        if sp.is_file() and sp.stat().st_size > 0:
            shard_name = sp.parent.name
            for r in gb.read_tsv(sp):
                rc = dict(r)
                rc.setdefault("shard", shard_name)
                if not rc.get("rel_pdb_path") and rc.get("design_id"):
                    cand = sp.parent / "passing_pdbs" / f"{rc['design_id']}.pdb"
                    if cand.exists():
                        rc["struct_pdb"] = str(cand)
                elif rc.get("rel_pdb_path") and (sp.parent / rc["rel_pdb_path"]).exists():
                    rc["struct_pdb"] = str(sp.parent / rc["rel_pdb_path"])
                merged.append(rc)
    return merged


# ---------------- AF3 JSON Builders (WT_LECTIN & Free A3G3F) ----------------
def build_free_a3g3f_af3_json(
    *,
    name: str,
    binder_seq: str,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for standalone 12-sugar `A3G3F` (`C..N`) + binder (`B`)."""
    b_seq = str(binder_seq).strip().upper()
    nodes = hall_pred.GLYCOFORM_TREES["A3G3F"]
    sequences: list[dict[str, Any]] = [
        {
            "protein": {
                "id": "B",
                "sequence": b_seq,
                "unpairedMsa": f">B\n{b_seq}\n",
                "pairedMsa": "",
                "templates": [],
            }
        }
    ]
    chain_map: dict[str, str] = {}
    bonded_pairs: list[list[list[Any]]] = []
    for idx, node in enumerate(nodes):
        cid = chr(ord("C") + idx)
        chain_map[node.node_id] = cid
        sequences.append({"ligand": {"id": cid, "ccdCodes": [node.ccd]}})
    for node in nodes:
        if node.parent_id == "ASN":
            continue
        bonded_pairs.append(
            [
                [chain_map[node.parent_id], 1, node.parent_atom],
                [chain_map[node.node_id], 1, node.child_atom],
            ]
        )
    return {
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
        "bondedAtomPairs": bonded_pairs,
    }


def build_arm2_n624_a3g3f_af3_json(
    *,
    name: str,
    arm2_seq: str,
    binder_seq: str,
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 v1 JSON for intact `arm2` glycosylated with `A3G3F` at `N624` (`189`, chains `C..N`) + binder (`B`)."""
    state_spec = {
        "name": "arm2_n624_a3g3f",
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": arm2_seq},
            {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": int(w10.ARM2_N624_POS),
                "glycoform": "A3G3F",
            },
        ],
    }
    return hall_pred.build_state_af3_json(
        name=name,
        state_spec=state_spec,
        protomer_seqs={"B": binder_seq},
        msa_cache=msa_cache,
        seed=seed,
    )


def evaluate_wt_lectin_fusion_geometry(
    cif_path: Path,
    *,
    binder_chain: str = "B",
    arm2_chain: str = "A",
    sugar_chains: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute `best_fusion_term` (`N`/`C`), terminus RASA, glycan-centroid dist, and N523 geodesic for Gal-3C on `arm2_a3g3f`."""
    atoms = w10.parse_struct_heavy_atoms(cif_path)
    a_atoms = [a for a in atoms if str(a["chain"]) == arm2_chain]
    b_atoms = [a for a in atoms if str(a["chain"]) == binder_chain]
    if sugar_chains is None:
        g_set = {str(a["chain"]) for a in atoms if str(a["chain"]) not in (arm2_chain, binder_chain)}
    else:
        g_set = set(sugar_chains)
    g_pts = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in g_set], dtype=np.float64)
    gly_cent = g_pts.mean(axis=0) if len(g_pts) else np.zeros(3, dtype=np.float64)
    return w10.evaluate_m2_directed_terminus(a_atoms, b_atoms, gly_cent)


# ---------------- Stage S0 / S1 M1 Leads & Multi-State Polish ----------------
def load_dryrun_m1_leads(
    dryrun_dir: Path,
    lead_ids: Sequence[str] = DEFAULT_DRYRUN_M1_LEADS,
) -> list[dict[str, Any]]:
    """Load the named Wave-10 dry-run M1 leads from `m1_master.tsv` / `m1_graft.tsv`."""
    m1_dir = Path(dryrun_dir) / "m1"
    by_id: dict[str, dict[str, str]] = {}
    for fname in ("m1_graft.tsv", "m1_master.tsv"):
        p = m1_dir / fname
        if p.exists():
            for r in gb.read_tsv(p):
                did = str(r.get("design_id") or "").strip()
                if did:
                    merged = dict(by_id.get(did, {}))
                    merged.update({k: v for k, v in r.items() if v not in (None, "")})
                    by_id[did] = merged

    leads: list[dict[str, Any]] = []
    for did in lead_ids:
        if did not in by_id:
            raise ValueError(f"Dry-run M1 lead {did!r} not found in {m1_dir}")
        row = dict(by_id[did])
        seq = str(row.get("sequence") or "").strip().upper()
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"Dry-run M1 lead {did} violates 0/0/0 hygiene: {hyg}")
        row.update(hyg)
        leads.append(row)
    return leads


def _m1_state_tuple(target_option: str) -> tuple[tuple[str, str], tuple[str, str], tuple[str, str]]:
    if target_option == "opt1a":
        return (("pos", "opt1a_pos"), ("neg1", "opt1a_neg1"), ("neg2", "neg2_man3"))
    return (("pos", "opt1b_pos"), ("neg1", "opt1b_neg1"), ("neg2", "neg2_man3"))


def run_m1_3seed_af3(
    *,
    design_id: str,
    binder_seq: str,
    target_option: str,
    ref_design_pdb: Path | None,
    out_root: Path,
    runner: Any,
    seeds: Sequence[int] = (1, 2, 3),
) -> dict[str, Any]:
    """Run 3-seed AF3 `[+target, -neg1, -neg2]` on one M1 sequence and summarize mean/std metrics."""
    states = _m1_state_tuple(target_option)
    per_seed: list[dict[str, Any]] = []
    pos_cifs: list[Path] = []
    for s_val in seeds:
        st_res: dict[str, Any] = {}
        for skey, gkey in states:
            jname = f"{design_id}_{skey}_s{s_val}".lower()
            od = out_root / jname
            if (od / f"{jname}_summary_confidences.json").exists():
                cif_p, summ, conf = hall_pred._read_af3_outputs(od, jname)
            else:
                pl = w10.build_m1_af3_json(name=jname, binder_seq=binder_seq, state_key=gkey, seed=int(s_val))
                cif_p, summ, conf = runner.predict_json(pl, od, jname)
            if skey == "pos":
                pos_cifs.append(cif_p)
            st_res[skey] = w10.compute_m1_af3_metrics(
                cif_path=cif_p,
                summary=summ,
                confidences=conf,
                ref_design_pdb=ref_design_pdb if skey == "pos" else None,
            )
        pos, neg1, neg2 = st_res["pos"], st_res["neg1"], st_res["neg2"]
        per_seed.append(
            {
                "seed": int(s_val),
                "pos_ipTM": float(pos["ipTM"]),
                "pos_ipSAE": float(pos["ipSAE"]),
                "neg1_ipTM": float(neg1["ipTM"]),
                "neg2_ipTM": float(neg2["ipTM"]),
                "delta_vs_neg1": float(pos["ipTM"]) - float(neg1["ipTM"]),
                "delta_vs_neg2": float(pos["ipTM"]) - float(neg2["ipTM"]),
                "binder_pLDDT": float(pos["binder_pLDDT"]),
                "ligand_RMSD": _as_float(pos["ligand_RMSD"], float("nan")),
                "glycan_hbonds": int(pos["glycan_hbonds"]),
            }
        )

    def _mean(k: str) -> float:
        vals = [x[k] for x in per_seed if not math.isnan(float(x[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    def _std(k: str) -> float:
        vals = [x[k] for x in per_seed if not math.isnan(float(x[k]))]
        return float(np.std(vals)) if vals else 0.0

    rmsd_m = _mean("ligand_RMSD")
    return {
        "pos_ipTM_mean": round(_mean("pos_ipTM"), 4),
        "pos_ipTM_std": round(_std("pos_ipTM"), 4),
        "pos_ipSAE_mean": round(_mean("pos_ipSAE"), 4),
        "neg1_ipTM_mean": round(_mean("neg1_ipTM"), 4),
        "neg2_ipTM_mean": round(_mean("neg2_ipTM"), 4),
        "delta_vs_neg1_mean": round(_mean("delta_vs_neg1"), 4),
        "delta_vs_neg2_mean": round(_mean("delta_vs_neg2"), 4),
        "binder_pLDDT_mean": round(_mean("binder_pLDDT"), 2),
        "ligand_RMSD_mean": round(rmsd_m, 4) if not math.isnan(rmsd_m) else "",
        "glycan_hbonds_mean": round(_mean("glycan_hbonds"), 2),
        "best_pos_cif": str(pos_cifs[0]) if pos_cifs else "",
    }


def _compute_m1_pose_exit_and_graft(
    struct_path: Path,
    *,
    target_option: str,
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate reducing-end `Man C1` RASA (`>= 0.40`) & `arm2 A3G3F` 0-clash graft on a binder+sugar pose."""
    atoms = w10.parse_struct_heavy_atoms(struct_path)
    b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
    s_atoms = [a for a in atoms if str(a["chain"]) != "B"]
    if not b_atoms or not s_atoms:
        return {"man_c1_rasa": 0.0, "man_c1_exit_ok": 0, "graft_0clash_ok": 0, "graft_total_clash_3A": 999, "graft_pass": 0}
    # In AF3 free-sugar JSON, chain 'C' is always the reducing-end MAN!
    s_chains = sorted({str(a["chain"]) for a in s_atoms})
    if "C" in s_chains:
        red_chain = "C"
        distal_chains = tuple(c for c in s_chains if c != "C")
    else:
        red_chain = w10.OPT1A_CHAINS[0] if target_option == "opt1a" else w10.OPT1B_CHAINS[0]
        distal_chains = w10.OPT1A_DISTAL_CHAINS if target_option == "opt1a" else w10.OPT1B_DISTAL_CHAINS
    ev = w10.compute_m1_exit_vector_and_burial(
        b_atoms,
        s_atoms,
        reducing_chain=red_chain,
        distal_chains=distal_chains,
    )
    gr = w10.graft_m1_onto_arm2_a3g3f(
        b_atoms,
        s_atoms,
        ref_arm2_atoms,
        target_option=target_option,
        clash_cutoff=3.0,
    )
    exit_ok = int(float(ev["man_c1_rasa"]) >= 0.40)
    graft_pass = int(exit_ok == 1 and int(gr["graft_0clash_ok"]) == 1)
    return {**ev, **gr, "man_c1_exit_ok": exit_ok, "graft_pass": graft_pass}


def compute_m1_polish_objective(
    *,
    pos_metrics: Mapping[str, Any],
    neg1_metrics: Mapping[str, Any],
    neg2_metrics: Mapping[str, Any],
    graft_metrics: Mapping[str, Any],
) -> float:
    """Multi-state specificity objective `J` (higher = better) preserving Man-C1 exit & 0-clash graft."""
    pos_ip = float(pos_metrics["ipTM"])
    pos_sae = float(pos_metrics["ipSAE"])
    n1_ip = float(neg1_metrics["ipTM"])
    n2_ip = float(neg2_metrics["ipTM"])
    plddt_frac = float(pos_metrics["binder_pLDDT"]) / 100.0
    hb = float(pos_metrics["glycan_hbonds"])
    rasa = float(graft_metrics.get("man_c1_rasa", 0.0))
    clash = float(graft_metrics.get("graft_total_clash_3A", 0))
    rasa_pen = 1.5 * max(0.0, 0.40 - rasa)
    clash_pen = 0.05 * clash
    return float(
        1.0 * pos_ip
        + 0.50 * pos_sae
        + 0.65 * (pos_ip - n1_ip)
        + 0.55 * (pos_ip - n2_ip)
        + 0.15 * plddt_frac
        + 0.02 * hb
        - rasa_pen
        - clash_pen
    )


def _select_m1_mutable_positions(
    struct_path: Path,
    binder_seq: str,
    *,
    chain_id: str = "B",
    interface_dist: float = 6.5,
) -> list[int]:
    """Select solvent-exposed + sugar-interface 0-based positions via `af3_hall`, protecting core."""
    cx = hall_struct.load_structure(struct_path, target_chain="A", binder_chain=chain_id)
    ch = cx.all_chains.get(chain_id)
    if ch is None or ch.n_res == 0:
        return list(range(len(binder_seq)))
    surf_pos = set(hall_struct.compute_interface_mask(cx, interface_dist=interface_dist, mutable_chain=chain_id))
    # Also include solvent-exposed positions via af3_hall.solubility.surface_indices
    try:
        from af3_hall.solubility import surface_indices

        surf_pos |= set(surface_indices(ch, hall_cfg.AA3_TO_1, 0.25))
    except Exception:
        pass
    pos = sorted(i for i in surf_pos if 0 <= i < len(binder_seq))
    return pos or list(range(len(binder_seq)))


def polish_m1_multistate_af3_hall(
    *,
    design_id: str,
    init_seq: str,
    target_option: str,
    init_struct_pdb: Path,
    ref_arm2_atoms: Sequence[Mapping[str, Any]],
    out_dir: Path,
    runner: Any,
    steps: int = 25,
    seed: int = 1,
) -> dict[str, Any]:
    """Run short 25-step Hot-JAX `af3_hall`-style simulated-annealing polish `[+target, -neg1, -neg2]`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state_json = out_dir / "polish_best.json"
    if state_json.exists():
        saved = json.loads(state_json.read_text(encoding="utf-8"))
        if w10.count_seq_hygiene(saved.get("best_seq", ""))["hygiene_000_ok"] == 1:
            return saved

    seq0 = init_seq.strip().upper()
    hyg0 = w10.count_seq_hygiene(seq0)
    if hyg0["hygiene_000_ok"] != 1:
        raise ValueError(f"M1 polish input {design_id} violates 0/0/0 hygiene: {hyg0}")

    rng = np.random.default_rng(int(seed) + (zlib.crc32(design_id.encode()) % 10000))
    mut_positions = _select_m1_mutable_positions(init_struct_pdb, seq0) if init_struct_pdb.exists() else list(range(len(seq0)))
    states = _m1_state_tuple(target_option)

    def _eval_seq(seq_cand: str, tag: str, *, eval_negs: bool = True, cur_neg_fallback: tuple[dict, dict] | None = None) -> dict[str, Any]:
        hyg = w10.count_seq_hygiene(seq_cand)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"Hygiene violation in proposal {tag}: {hyg}")
        res: dict[str, Any] = {}
        pos_cif: Path | None = None
        for skey, gkey in states:
            if skey != "pos" and not eval_negs and cur_neg_fallback is not None:
                res[skey] = cur_neg_fallback[0] if skey == "neg1" else cur_neg_fallback[1]
                continue
            jn = f"{design_id}_{tag}_{skey}".lower()
            od = out_dir / "steps" / tag / skey
            pl = w10.build_m1_af3_json(name=jn, binder_seq=seq_cand, state_key=gkey, seed=1)
            cp, sm, cf = runner.predict_json(pl, od, jn)
            if skey == "pos":
                pos_cif = cp
            res[skey] = w10.compute_m1_af3_metrics(cif_path=cp, summary=sm, confidences=cf)

        gr = (
            _compute_m1_pose_exit_and_graft(pos_cif, target_option=target_option, ref_arm2_atoms=ref_arm2_atoms)
            if pos_cif is not None
            else {"man_c1_rasa": 0.0, "man_c1_exit_ok": 0, "graft_0clash_ok": 0, "graft_total_clash_3A": 999, "graft_pass": 0}
        )
        j_val = compute_m1_polish_objective(
            pos_metrics=res["pos"], neg1_metrics=res["neg1"], neg2_metrics=res["neg2"], graft_metrics=gr,
        )
        return {"seq": seq_cand, "pos": res["pos"], "neg1": res["neg1"], "neg2": res["neg2"], "graft": gr, "J": j_val, "pos_cif": str(pos_cif or "")}

    cur = _eval_seq(seq0, "s00", eval_negs=True)
    best = dict(cur)
    # Track best sequence preserving strict Man-C1 >= 0.40 + 0-clash graft
    best_clean = dict(cur) if int(cur["graft"]["graft_pass"]) == 1 else None
    seen_seqs: set[str] = {seq0}

    for st in range(1, int(steps) + 1):
        n_mut = 2 if st <= max(1, int(steps) // 3) else 1
        prop = hall_prop.propose_mutant(
            rng,
            cur["seq"],
            mut_positions,
            n_mut=n_mut,
            method="carb_blosum",
            blosum_temp=1.0,
            exclude_aa="CP",
            forbid_sequon=True,
            wf_cap_frac=0.12,
            step=st,
        )
        cand_seq = str(prop["seq"]).strip().upper()
        if cand_seq in seen_seqs or w10.count_seq_hygiene(cand_seq)["hygiene_000_ok"] != 1:
            continue
        seen_seqs.add(cand_seq)

        # Evaluate positive state + graft first; evaluate negatives when pos stays viable or every 3 steps
        pos_only = _eval_seq(cand_seq, f"s{st:02d}", eval_negs=False, cur_neg_fallback=(cur["neg1"], cur["neg2"]))
        pos_viable = float(pos_only["pos"]["ipTM"]) >= float(cur["pos"]["ipTM"]) - 0.06 and int(pos_only["graft"]["graft_pass"]) == 1
        if pos_viable or (st % 3 == 0):
            ev = _eval_seq(cand_seq, f"s{st:02d}", eval_negs=True)
        else:
            ev = pos_only

        # Strictly require preserving graft_pass=1 once clean
        if best_clean is not None and int(ev["graft"]["graft_pass"]) != 1:
            continue

        temp = max(0.005, 0.04 * (0.5 ** ((st - 1) / max(1.0, steps / 2.5))))
        dj = float(ev["J"]) - float(cur["J"])
        if dj >= 0.0 or float(rng.random()) < math.exp(dj / temp):
            cur = ev
        if float(ev["J"]) > float(best["J"]):
            best = dict(ev)
        if int(ev["graft"]["graft_pass"]) == 1 and (best_clean is None or float(ev["J"]) > float(best_clean["J"])):
            best_clean = dict(ev)

    pick = best_clean if best_clean is not None else best
    summary = {
        "design_id": design_id,
        "init_seq": seq0,
        "best_seq": pick["seq"],
        "init_J": round(float(cur["J"]) if pick["seq"] == seq0 else float(_eval_seq(seq0, "s00")["J"]), 4),
        "best_J": round(float(pick["J"]), 4),
        "best_pos_ipTM_s1": pick["pos"]["ipTM"],
        "best_neg1_ipTM_s1": pick["neg1"]["ipTM"],
        "best_neg2_ipTM_s1": pick["neg2"]["ipTM"],
        "polish_man_c1_rasa": pick["graft"].get("man_c1_rasa", ""),
        "polish_graft_total_clash_3A": pick["graft"].get("graft_total_clash_3A", ""),
        "polish_graft_pass": int(pick["graft"].get("graft_pass", 0)),
        "mutations_from_init": hall_prop.mutation_string(seq0, pick["seq"]),
        "steps_run": int(steps),
    }
    state_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------- Stage S0 Execution ----------------
def cmd_stage_s0(args: argparse.Namespace) -> int:
    """Stage S0: 3-seed AF3 + 25-step polish on dry-run M1 leads AND `WT_LECTIN-Gal3C-C173S` calibration."""
    run = Path(args.run)
    s0_dir = run / "s0"
    s0_dir.mkdir(parents=True, exist_ok=True)
    dryrun_dir = Path(args.dryrun_dir)
    ref_arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = _extract_chain_seq_from_atoms(ref_arm2_atoms, "A")
    msa_path = Path(args.msa_json) if args.msa_json and Path(args.msa_json).exists() else None
    msa_cache = {("", arm2_seq): hall_pred.extract_msa_fields(msa_path, arm2_seq)} if msa_path else None

    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PROD_AF3_BUCKETS,
    )

    # 1. Wave-10 dry-run M1 leads: 3-seed baseline -> 25-step polish -> 3-seed polished
    leads = load_dryrun_m1_leads(dryrun_dir)
    base_rows: list[dict[str, Any]] = []
    polished_rows: list[dict[str, Any]] = []
    for r in leads:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        seq0 = str(r["sequence"]).strip().upper()
        ref_pdb = Path(str(r.get("struct_pdb") or "")) if r.get("struct_pdb") else None

        m_base = run_m1_3seed_af3(
            design_id=f"{did}_base",
            binder_seq=seq0,
            target_option=opt,
            ref_design_pdb=ref_pdb,
            out_root=s0_dir / "af3_m1_base",
            runner=runner,
            seeds=seeds,
        )
        base_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M1",
                    parent_backbone_id=str(r["parent_backbone_id"]),
                    sequence_track=str(r.get("sequence_track") or "ligand_mpnn"),
                    parent_wt_id=did,
                    oracle_seed=",".join(map(str, seeds)),
                    seq=seq0,
                ),
                "design_id": did,
                "target_option": opt,
                "binder_len": len(seq0),
                "sequence": seq0,
                "struct_pdb": str(ref_pdb or ""),
                "man_c1_rasa": r.get("man_c1_rasa", ""),
                "graft_total_clash_3A": r.get("graft_total_clash_3A", ""),
                "graft_pass": r.get("graft_pass", ""),
                **m_base,
            }
        )

        pol = polish_m1_multistate_af3_hall(
            design_id=did,
            init_seq=seq0,
            target_option=opt,
            init_struct_pdb=ref_pdb or Path("/dev/null"),
            ref_arm2_atoms=ref_arm2_atoms,
            out_dir=s0_dir / "polish" / did,
            runner=runner,
            steps=int(args.polish_steps),
            seed=int(args.seed),
        )
        best_seq = str(pol["best_seq"])
        m_pol = run_m1_3seed_af3(
            design_id=f"{did}_pol",
            binder_seq=best_seq,
            target_option=opt,
            ref_design_pdb=ref_pdb,
            out_root=s0_dir / "af3_m1_polished",
            runner=runner,
            seeds=seeds,
        )
        pol_did = f"{did}_hall25"
        polished_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M1",
                    parent_backbone_id=str(r["parent_backbone_id"]),
                    sequence_track="af3_hall_polish",
                    parent_wt_id=did,
                    mutation_set=str(pol["mutations_from_init"]),
                    oracle_seed=",".join(map(str, seeds)),
                    seq=best_seq,
                ),
                "design_id": pol_did,
                "target_option": opt,
                "binder_len": len(best_seq),
                "sequence": best_seq,
                "struct_pdb": str(ref_pdb or ""),
                "man_c1_rasa": pol["polish_man_c1_rasa"],
                "graft_total_clash_3A": pol["polish_graft_total_clash_3A"],
                "graft_pass": pol["polish_graft_pass"],
                **m_pol,
            }
        )

    w10.write_lineage_tsv(s0_dir / "m1_dryrun_leads_3seed.tsv", base_rows)
    polished_rows.sort(
        key=lambda x: (-int(x.get("graft_pass") or 0), -float(x["pos_ipTM_mean"]), -float(x["delta_vs_neg1_mean"]))
    )
    w10.write_lineage_tsv(s0_dir / "m1_dryrun_polished.tsv", polished_rows)

    # 2. WT_LECTIN-* positive control calibration (Human Gal-3C C173S & R186S)
    wt_specs = (
        ("WT_LECTIN-Gal3C-C173S", GAL3C_C173S_SEQ, "WT", 0),
        ("WT_LECTIN-Gal3C-C173S-R186S", GAL3C_C173S_R186S_SEQ, "R186S", 1),
    )
    wt_rows: list[dict[str, Any]] = []
    wt_seeds = tuple(int(x.strip()) for x in str(args.wt_seeds).split(",") if x.strip())
    for w_id, w_seq, mset, is_ctl in wt_specs:
        hyg = w10.count_seq_hygiene(w_seq)
        if hyg["cys_cnt"] != 0:
            raise ValueError(f"{w_id} must have 0 Cys, got {hyg['cys_cnt']}")
        # LacNAc-Man (opt1a_pos), free A3G3F, arm2_n624_a3g3f across wt_seeds
        lac_ips, lac_saes, a3_ips, a3_saes, arm2_ips, arm2_saes = [], [], [], [], [], []
        last_arm2_cif: Path | None = None
        for sv in wt_seeds:
            j_lac = f"{w_id}_lacnac_s{sv}".lower()
            d_lac = s0_dir / "wt_lectin_af3" / j_lac
            cp, sm, cf = (
                hall_pred._read_af3_outputs(d_lac, j_lac)
                if (d_lac / f"{j_lac}_summary_confidences.json").exists()
                else runner.predict_json(w10.build_m1_af3_json(name=j_lac, binder_seq=w_seq, state_key="opt1a_pos", seed=sv), d_lac, j_lac)
            )
            m_l = w10.compute_m1_af3_metrics(cif_path=cp, summary=sm, confidences=cf)
            lac_ips.append(float(m_l["ipTM"]))
            lac_saes.append(float(m_l["ipSAE"]))

            j_a3 = f"{w_id}_a3g3f_s{sv}".lower()
            d_a3 = s0_dir / "wt_lectin_af3" / j_a3
            cp3, sm3, cf3 = (
                hall_pred._read_af3_outputs(d_a3, j_a3)
                if (d_a3 / f"{j_a3}_summary_confidences.json").exists()
                else runner.predict_json(build_free_a3g3f_af3_json(name=j_a3, binder_seq=w_seq, seed=sv), d_a3, j_a3)
            )
            m_3 = w10.compute_m1_af3_metrics(cif_path=cp3, summary=sm3, confidences=cf3)
            a3_ips.append(float(m_3["ipTM"]))
            a3_saes.append(float(m_3["ipSAE"]))

            j_a2 = f"{w_id}_arm2_a3g3f_s{sv}".lower()
            d_a2 = s0_dir / "wt_lectin_af3" / j_a2
            cp2, sm2, cf2 = (
                hall_pred._read_af3_outputs(d_a2, j_a2)
                if (d_a2 / f"{j_a2}_summary_confidences.json").exists()
                else runner.predict_json(
                    build_arm2_n624_a3g3f_af3_json(name=j_a2, arm2_seq=arm2_seq, binder_seq=w_seq, msa_cache=msa_cache, seed=sv),
                    d_a2,
                    j_a2,
                )
            )
            last_arm2_cif = cp2
            m_2 = gb.extract_af3_chain_iptms(sm2, bare=False)
            cpx2 = hall_struct.load_structure(cp2, target_chain="A", binder_chain="B")
            ips2 = hall_score.compute_ipsae_min(
                np.asarray(cf2["pae"], dtype=np.float64),
                list(cf2["token_chain_ids"]),
                token_coords=hall_struct.extract_token_coords(cpx2, list(cf2["token_chain_ids"])),
                target_chain="A",
                binder_chain="B",
                glycan_chains=sorted(cpx2.glycan_chains.keys()),
            )
            arm2_ips.append(float(m_2["glyco_ipTM"]))
            arm2_saes.append(float(ips2["ipsae_glycan_min"]))

        fgeom = evaluate_wt_lectin_fusion_geometry(last_arm2_cif) if last_arm2_cif else {}
        wt_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M1",
                    parent_backbone_id="PDB_9GF1_LGALS3_113_250",
                    sequence_track="wt_lectin_control",
                    parent_wt_id="WT_LECTIN-Gal3C-C173S",
                    mutation_set=mset,
                    oracle_seed=",".join(map(str, wt_seeds)),
                    seq=w_seq,
                ),
                "design_id": w_id,
                "is_ctl": is_ctl,
                "proline_waiver": "APPROVED_WT_LECTIN_ONLY",
                "binder_len": len(w_seq),
                "sequence": w_seq,
                "lacnac_ipTM_mean": round(float(np.mean(lac_ips)), 4),
                "lacnac_ipSAE_mean": round(float(np.mean(lac_saes)), 4),
                "free_a3g3f_ipTM_mean": round(float(np.mean(a3_ips)), 4),
                "free_a3g3f_ipSAE_mean": round(float(np.mean(a3_saes)), 4),
                "arm2_a3g3f_glyco_ipTM_mean": round(float(np.mean(arm2_ips)), 4),
                "arm2_a3g3f_glyco_ipSAE_mean": round(float(np.mean(arm2_saes)), 4),
                "arm2_af3_cif": str(last_arm2_cif or ""),
                "best_fusion_term": fgeom.get("best_fusion_term", "N"),
                "term_rasa_complex": fgeom.get("term_rasa_complex", ""),
                "d_term_glycent": fgeom.get("d_term_glycent", ""),
                "geodesic_n523": fgeom.get("geodesic_n523", ""),
            }
        )
    w10.write_lineage_tsv(s0_dir / "wt_lectin_gal3c_af3.tsv", wt_rows)
    LOG.info("stage_s0 DONE: %d polished M1 leads + %d WT_LECTIN controls", len(polished_rows), len(wt_rows))
    return 0


# ---------------- Stage S1: Colab M1 Streaming & Diversity Selection ----------------
def select_diverse_colab_m1_shortlist(
    rows: Sequence[Mapping[str, Any]],
    *,
    colab_dir: Path,
    max_total: int = 120,
) -> list[dict[str, Any]]:
    """Filter Colab M1 to `0/0/0` + `graft_pass=1`, deduplicate by `parent_backbone_id`, balance `opt1b` & `opt1a`."""
    clean: list[dict[str, Any]] = []
    for r in rows:
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq:
            continue
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1:
            continue
        if _as_int(r.get("graft_pass")) != 1:
            continue
        pdb_p = _resolve_colab_pdb(r, colab_dir)
        rc = dict(r)
        rc.update(hyg)
        rc["sequence"] = seq
        rc["struct_pdb"] = str(pdb_p) if pdb_p is not None else str(r.get("struct_pdb") or "")
        clean.append(rc)

    clean.sort(
        key=lambda x: (
            -_as_float(x.get("distal_burial")),
            -_as_int(x.get("sugar_contacts_45")),
            -_as_float(x.get("mpnn_conf")),
            str(x.get("design_id") or ""),
        )
    )
    by_bb: dict[str, dict[str, Any]] = {}
    for x in clean:
        bb = str(x.get("parent_backbone_id") or x.get("design_id") or "")
        if bb not in by_bb:
            by_bb[bb] = x
    diverse = list(by_bb.values())
    opt1b = [x for x in diverse if str(x.get("target_option")) == "opt1b"]
    opt1a = [x for x in diverse if str(x.get("target_option")) == "opt1a"]

    half = max_total // 2
    picked: list[dict[str, Any]] = opt1b[:half] + opt1a[:half]
    picked_ids = {str(x["design_id"]) for x in picked}
    for pool in (opt1b[half:], opt1a[half:], diverse):
        for x in pool:
            if len(picked) >= max_total:
                break
            if str(x["design_id"]) not in picked_ids:
                picked.append(x)
                picked_ids.add(str(x["design_id"]))
    return picked[:max_total]


def cmd_stage_s1(args: argparse.Namespace) -> int:
    """Stage S1: Stream Colab M1 (`<= 120` diverse BBs) -> AF3 counter-screen -> 3-seed + polish on top `<= 8`."""
    run = Path(args.run)
    s1_dir = run / "s1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    colab_m1_dir = Path(args.colab_m1_dir)
    raw_rows = load_colab_merged_or_shards(colab_m1_dir, "m1_colab_merged.tsv", "*/m1_passing.tsv")
    shortlist = select_diverse_colab_m1_shortlist(raw_rows, colab_dir=colab_m1_dir, max_total=int(args.max_shortlist))
    w10.write_lineage_tsv(s1_dir / "m1_colab_shortlist.tsv", shortlist)
    if not shortlist:
        w10.write_lineage_tsv(s1_dir / "m1_colab_af3_screen.tsv", [])
        w10.write_lineage_tsv(s1_dir / "m1_colab_champions_polished.tsv", [])
        return 0

    ref_arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PROD_AF3_BUCKETS,
    )

    screen_rows: list[dict[str, Any]] = []
    for r in shortlist:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        seq = str(r["sequence"]).strip().upper()
        ref_pdb = Path(r["struct_pdb"]) if r.get("struct_pdb") and Path(r["struct_pdb"]).exists() else None
        st_res: dict[str, Any] = {}
        for skey, gkey in _m1_state_tuple(opt):
            jn = f"{did}_{skey}".lower()
            od = s1_dir / "af3_screen" / jn
            cp, sm, cf = (
                hall_pred._read_af3_outputs(od, jn)
                if (od / f"{jn}_summary_confidences.json").exists()
                else runner.predict_json(w10.build_m1_af3_json(name=jn, binder_seq=seq, state_key=gkey, seed=1), od, jn)
            )
            st_res[skey] = w10.compute_m1_af3_metrics(
                cif_path=cp, summary=sm, confidences=cf, ref_design_pdb=ref_pdb if skey == "pos" else None
            )
        pos, neg1, neg2 = st_res["pos"], st_res["neg1"], st_res["neg2"]
        screen_rows.append(
            {
                **r,
                "oracle_seed": 1,
                "pos_ipTM": pos["ipTM"],
                "pos_ipSAE": pos["ipSAE"],
                "neg1_ipTM": neg1["ipTM"],
                "neg2_ipTM": neg2["ipTM"],
                "delta_vs_neg1": round(float(pos["ipTM"]) - float(neg1["ipTM"]), 4),
                "delta_vs_neg2": round(float(pos["ipTM"]) - float(neg2["ipTM"]), 4),
                "binder_pLDDT": pos["binder_pLDDT"],
                "ligand_RMSD": pos["ligand_RMSD"],
                "glycan_hbonds": pos["glycan_hbonds"],
            }
        )

    screen_rows.sort(
        key=lambda x: (-float(x["pos_ipTM"]), -float(x["delta_vs_neg1"]), -float(x["delta_vs_neg2"]), -float(x["pos_ipSAE"]))
    )
    w10.write_lineage_tsv(s1_dir / "m1_colab_af3_screen.tsv", screen_rows)

    # Top <= 8 diverse-backbone champions (balanced opt1b & opt1a) -> 3-seed + 25-step polish
    max_champ = int(args.max_champions)
    opt1b_c = [x for x in screen_rows if str(x["target_option"]) == "opt1b"][: max_champ // 2]
    opt1a_c = [x for x in screen_rows if str(x["target_option"]) == "opt1a"][: max_champ // 2]
    champs = opt1b_c + opt1a_c
    seen_c = {str(x["design_id"]) for x in champs}
    for x in screen_rows:
        if len(champs) >= max_champ:
            break
        if str(x["design_id"]) not in seen_c:
            champs.append(x)
            seen_c.add(str(x["design_id"]))

    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    pol_rows: list[dict[str, Any]] = []
    for r in champs:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        seq0 = str(r["sequence"]).strip().upper()
        ref_pdb = Path(r["struct_pdb"]) if r.get("struct_pdb") and Path(r["struct_pdb"]).exists() else Path("/dev/null")
        pol = polish_m1_multistate_af3_hall(
            design_id=did,
            init_seq=seq0,
            target_option=opt,
            init_struct_pdb=ref_pdb,
            ref_arm2_atoms=ref_arm2_atoms,
            out_dir=s1_dir / "polish" / did,
            runner=runner,
            steps=int(args.polish_steps),
            seed=int(args.seed),
        )
        m_pol = run_m1_3seed_af3(
            design_id=f"{did}_pol",
            binder_seq=str(pol["best_seq"]),
            target_option=opt,
            ref_design_pdb=ref_pdb if ref_pdb.exists() else None,
            out_root=s1_dir / "af3_champions_3seed",
            runner=runner,
            seeds=seeds,
        )
        pol_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M1",
                    parent_backbone_id=str(r["parent_backbone_id"]),
                    sequence_track="af3_hall_polish",
                    parent_wt_id=did,
                    mutation_set=str(pol["mutations_from_init"]),
                    oracle_seed=",".join(map(str, seeds)),
                    seq=str(pol["best_seq"]),
                ),
                "design_id": f"{did}_hall25",
                "target_option": opt,
                "binder_len": len(str(pol["best_seq"])),
                "sequence": str(pol["best_seq"]),
                "struct_pdb": str(r.get("struct_pdb") or ""),
                "man_c1_rasa": pol["polish_man_c1_rasa"],
                "graft_total_clash_3A": pol["polish_graft_total_clash_3A"],
                "graft_pass": pol["polish_graft_pass"],
                **m_pol,
            }
        )
    pol_rows.sort(
        key=lambda x: (-int(x.get("graft_pass") or 0), -float(x["pos_ipTM_mean"]), -float(x["delta_vs_neg1_mean"]))
    )
    w10.write_lineage_tsv(s1_dir / "m1_colab_champions_polished.tsv", pol_rows)
    LOG.info("stage_s1 DONE: %d shortlisted -> %d screened -> %d polished", len(shortlist), len(screen_rows), len(pol_rows))
    return 0


# ---------------- Stage S1B: Arm 1B Complexa Screen + Selective 3-Seed Validation ----------------
def m1_specificity_score(row: Mapping[str, Any]) -> float:
    """Specificity-aware composite score: `pos_ipTM + 1.5 * min(delta_vs_neg1, delta_vs_neg2)`."""
    if row.get("pos_ipTM_mean") not in (None, ""):
        pos = _as_float(row.get("pos_ipTM_mean"))
        d1 = _as_float(row.get("delta_vs_neg1_mean"))
        d2 = _as_float(row.get("delta_vs_neg2_mean"))
    else:
        pos = _as_float(row.get("pos_ipTM"))
        d1 = _as_float(row.get("delta_vs_neg1"))
        d2 = _as_float(row.get("delta_vs_neg2"))
    return float(pos + 1.5 * min(d1, d2))


def select_complexa_m1_shortlist(
    rows: Sequence[Mapping[str, Any]],
    *,
    colab_dir: Path,
    max_total: int = 60,
) -> list[dict[str, Any]]:
    """Select up to `max_total` diverse `arm1b_complexa` (`0/0/0`, `graft_pass=1`): all `opt1a` + top `opt1b`."""
    clean: list[dict[str, Any]] = []
    for r in rows:
        arm = str(r.get("gen_arm") or "").strip().lower()
        if arm != "arm1b_complexa" and "complexa" not in arm:
            continue
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq:
            continue
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1 or _as_int(r.get("graft_pass")) != 1:
            continue
        pdb_p = _resolve_colab_pdb(r, colab_dir)
        rc = dict(r)
        rc.update(hyg)
        rc["sequence"] = seq
        rc["struct_pdb"] = str(pdb_p) if pdb_p is not None else str(r.get("struct_pdb") or "")
        clean.append(rc)

    clean.sort(
        key=lambda x: (
            -_as_float(x.get("distal_burial")),
            -_as_int(x.get("sugar_contacts_45")),
            -_as_float(x.get("mpnn_conf")),
            str(x.get("design_id") or ""),
        )
    )
    by_bb: dict[str, dict[str, Any]] = {}
    for x in clean:
        bb = str(x.get("parent_backbone_id") or x.get("design_id") or "")
        if bb not in by_bb:
            by_bb[bb] = x
    diverse = list(by_bb.values())
    opt1a = [x for x in diverse if str(x.get("target_option")) == "opt1a"]
    opt1b = [x for x in diverse if str(x.get("target_option")) == "opt1b"]

    picked: list[dict[str, Any]] = list(opt1a[:max_total])
    rem = max(0, max_total - len(picked))
    if rem > 0:
        picked.extend(opt1b[:rem])
    return picked[:max_total]


def select_s1b_and_s1_top_hits(
    complexa_screen_rows: Sequence[Mapping[str, Any]],
    rfd4_screen_rows: Sequence[Mapping[str, Any]],
    *,
    max_complexa: int = 4,
    max_rfd4: int = 4,
    rfd4_min_iptm: float = 0.80,
    rfd4_min_delta: float = 0.04,
) -> list[dict[str, Any]]:
    """Pick Top `max_complexa` Complexa hits + Top `max_rfd4` dual-selective unpolished RFD4 hits."""
    # 1. Complexa top hits (`graft_pass == 1`, ranked by specificity composite, dedup by parent_backbone_id)
    cpx_pool = [
        dict(r)
        for r in complexa_screen_rows
        if _as_int(r.get("graft_pass")) == 1
        and w10.count_seq_hygiene(str(r.get("sequence") or ""))["hygiene_000_ok"] == 1
    ]
    cpx_pool.sort(
        key=lambda x: (-m1_specificity_score(x), -_as_float(x.get("pos_ipTM")), -_as_float(x.get("pos_ipSAE")))
    )
    picked_cpx: list[dict[str, Any]] = []
    seen_bb: set[str] = set()
    for r in cpx_pool:
        bb = str(r.get("parent_backbone_id") or r.get("design_id") or "")
        if bb in seen_bb:
            continue
        seen_bb.add(bb)
        r["s1b_source"] = "arm1b_complexa"
        picked_cpx.append(r)
        if len(picked_cpx) >= max_complexa:
            break

    # 2. Unpolished dual-selective RFD4 hits from s1/m1_colab_af3_screen.tsv
    rfd_pool: list[dict[str, Any]] = []
    for r in rfd4_screen_rows:
        arm = str(r.get("gen_arm") or "").strip().lower()
        if arm and "rfd4" not in arm and arm != "arm1a_rfd4":
            continue
        if _as_int(r.get("graft_pass")) != 1:
            continue
        if w10.count_seq_hygiene(str(r.get("sequence") or ""))["hygiene_000_ok"] != 1:
            continue
        pos_ip = _as_float(r.get("pos_ipTM"))
        d_min = min(_as_float(r.get("delta_vs_neg1")), _as_float(r.get("delta_vs_neg2")))
        if pos_ip >= float(rfd4_min_iptm) and d_min >= float(rfd4_min_delta):
            rfd_pool.append(dict(r))
    rfd_pool.sort(
        key=lambda x: (-m1_specificity_score(x), -_as_float(x.get("pos_ipTM")), -_as_float(x.get("pos_ipSAE")))
    )
    picked_rfd: list[dict[str, Any]] = []
    for r in rfd_pool:
        bb = str(r.get("parent_backbone_id") or r.get("design_id") or "")
        if bb in seen_bb:
            continue
        seen_bb.add(bb)
        r["s1b_source"] = "arm1a_rfd4_unpolished"
        picked_rfd.append(r)
        if len(picked_rfd) >= max_rfd4:
            break

    return picked_cpx + picked_rfd


def cmd_stage_s1b_complexa(args: argparse.Namespace) -> int:
    """Stage S1B: Screen up to `60` `arm1b_complexa` designs -> 3-seed AF3 validation on Top 4 Complexa + Top 4 RFD4."""
    run = Path(args.run)
    s1_dir = run / "s1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    colab_m1_dir = Path(args.colab_m1_dir)
    raw_rows = load_colab_merged_or_shards(colab_m1_dir, "m1_colab_merged.tsv", "*/m1_passing.tsv")
    shortlist = select_complexa_m1_shortlist(raw_rows, colab_dir=colab_m1_dir, max_total=int(args.max_shortlist))
    w10.write_lineage_tsv(s1_dir / "m1_complexa_shortlist.tsv", shortlist)

    rfd4_screen_p = s1_dir / "m1_colab_af3_screen.tsv"
    rfd4_screen_rows = gb.read_tsv(rfd4_screen_p) if rfd4_screen_p.exists() else []

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PROD_AF3_BUCKETS,
    )

    screen_rows: list[dict[str, Any]] = []
    for r in shortlist:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        seq = str(r["sequence"]).strip().upper()
        ref_pdb = Path(r["struct_pdb"]) if r.get("struct_pdb") and Path(r["struct_pdb"]).exists() else None
        st_res: dict[str, Any] = {}
        for skey, gkey in _m1_state_tuple(opt):
            jn = f"{did}_{skey}".lower()
            od = s1_dir / "af3_screen" / jn
            cp, sm, cf = (
                hall_pred._read_af3_outputs(od, jn)
                if (od / f"{jn}_summary_confidences.json").exists()
                else runner.predict_json(w10.build_m1_af3_json(name=jn, binder_seq=seq, state_key=gkey, seed=1), od, jn)
            )
            st_res[skey] = w10.compute_m1_af3_metrics(
                cif_path=cp, summary=sm, confidences=cf, ref_design_pdb=ref_pdb if skey == "pos" else None
            )
        pos, neg1, neg2 = st_res["pos"], st_res["neg1"], st_res["neg2"]
        d1 = round(float(pos["ipTM"]) - float(neg1["ipTM"]), 4)
        d2 = round(float(pos["ipTM"]) - float(neg2["ipTM"]), 4)
        row_s = {
            **r,
            "oracle_seed": 1,
            "pos_ipTM": pos["ipTM"],
            "pos_ipSAE": pos["ipSAE"],
            "neg1_ipTM": neg1["ipTM"],
            "neg2_ipTM": neg2["ipTM"],
            "delta_vs_neg1": d1,
            "delta_vs_neg2": d2,
            "binder_pLDDT": pos["binder_pLDDT"],
            "ligand_RMSD": pos["ligand_RMSD"],
            "glycan_hbonds": pos["glycan_hbonds"],
        }
        row_s["specificity_score"] = round(m1_specificity_score(row_s), 4)
        screen_rows.append(row_s)

    screen_rows.sort(
        key=lambda x: (-float(x["specificity_score"]), -float(x["pos_ipTM"]), -float(x["pos_ipSAE"]))
    )
    w10.write_lineage_tsv(s1_dir / "m1_complexa_af3_screen.tsv", screen_rows)

    top_hits = select_s1b_and_s1_top_hits(
        screen_rows,
        rfd4_screen_rows,
        max_complexa=int(args.max_complexa),
        max_rfd4=int(args.max_rfd4),
    )
    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    sel_rows: list[dict[str, Any]] = []
    for r in top_hits:
        did = str(r["design_id"])
        opt = str(r["target_option"])
        seq = str(r["sequence"]).strip().upper()
        ref_pdb = Path(r["struct_pdb"]) if r.get("struct_pdb") and Path(r["struct_pdb"]).exists() else None
        m3 = run_m1_3seed_af3(
            design_id=did,
            binder_seq=seq,
            target_option=opt,
            ref_design_pdb=ref_pdb,
            out_root=s1_dir / "af3_selective_3seed",
            runner=runner,
            seeds=seeds,
        )
        row_out = {
            **w10.make_lineage_fields(
                module_role="M1",
                parent_backbone_id=str(r["parent_backbone_id"]),
                sequence_track=str(r.get("sequence_track") or "ligand_mpnn"),
                parent_wt_id=did,
                mutation_set="",
                oracle_seed=",".join(map(str, seeds)),
                seq=seq,
            ),
            "design_id": did,
            "target_option": opt,
            "gen_arm": str(r.get("gen_arm") or ""),
            "s1b_source": str(r.get("s1b_source") or ""),
            "binder_len": len(seq),
            "sequence": seq,
            "struct_pdb": str(r.get("struct_pdb") or ""),
            "man_c1_rasa": r.get("man_c1_rasa", ""),
            "graft_total_clash_3A": r.get("graft_total_clash_3A", ""),
            "graft_pass": r.get("graft_pass", 1),
            **m3,
        }
        row_out["specificity_score"] = round(m1_specificity_score(row_out), 4)
        sel_rows.append(row_out)

    sel_rows.sort(
        key=lambda x: (-float(x["specificity_score"]), -float(x["pos_ipTM_mean"]), -float(x["pos_ipSAE_mean"]))
    )
    w10.write_lineage_tsv(s1_dir / "m1_selective_3seed.tsv", sel_rows)
    LOG.info(
        "stage_s1b_complexa DONE: %d complexa shortlisted -> %d screened -> %d 3-seed selective validated",
        len(shortlist),
        len(screen_rows),
        len(sel_rows),
    )
    return 0


# ---------------- Stage S2: Colab M2 CPU ReGlyco + AF3 + 5-Rung Ladder ----------------
def project_m2_crop_binder_to_arm2(
    src_pdb: Path,
    arm2_atoms: Sequence[Mapping[str, Any]],
    out_pdb: Path,
) -> float:
    """Align M2 `Sushi4` crop PDB (single or multi-segment target chains + `Chain B`) onto contiguous `arm2` (`1..215`)."""
    atoms = w10.parse_struct_heavy_atoms(src_pdb)
    b_atoms = [a for a in atoms if str(a["chain"]) == "B"]
    target_chains_map: dict[str, list[dict[str, Any]]] = {}
    for a in atoms:
        ch = str(a["chain"])
        if ch != "B":
            target_chains_map.setdefault(ch, []).append(a)
    if not target_chains_map or not b_atoms:
        raise ValueError(f"Missing target chain or Chain B in {src_pdb}")

    arm2_prot = [a for a in arm2_atoms if str(a["chain"]) == "A" and str(a["group"] or "ATOM") == "ATOM"]
    arm2_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in arm2_prot
        if str(a["atom"]).strip() == "CA" and w10.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= w10.ARM2_S4_RANGE[1]
    }
    arm2_s4_nums = sorted(arm2_s4_ca)
    s4_seq = "".join(
        next(hall_cfg.AA3_TO_1.get(str(a["comp"]).upper(), "X") for a in arm2_prot if int(a["resnum"]) == rn)
        for rn in arm2_s4_nums
    )

    # Search Chain A first, then any split target chains (C, D, E, ...) for Sushi4 subsequence
    search_order = (["A"] if "A" in target_chains_map else []) + [
        ch for ch in target_chains_map if ch != "A"
    ]
    src_s4_nums: list[int] | None = None
    matched_atoms: list[dict[str, Any]] | None = None
    for ch in search_order:
        ch_atoms = target_chains_map[ch]
        ch_res_nums = sorted({int(a["resnum"]) for a in ch_atoms})
        ch_seq = "".join(
            next(hall_cfg.AA3_TO_1.get(str(a["comp"]).upper(), "X") for a in ch_atoms if int(a["resnum"]) == rn)
            for rn in ch_res_nums
        )
        pos = ch_seq.find(s4_seq)
        if pos >= 0:
            src_s4_nums = ch_res_nums[pos : pos + len(s4_seq)]
            matched_atoms = ch_atoms
            break
    if src_s4_nums is None or matched_atoms is None:
        raise ValueError(f"Sushi4 sequence not found in target chains {search_order} of {src_pdb}")
    src_s4_ca = {
        int(a["resnum"]): a["xyz"]
        for a in matched_atoms
        if str(a["atom"]).strip() == "CA" and int(a["resnum"]) in set(src_s4_nums)
    }
    mob = np.asarray([src_s4_ca[r] for r in src_s4_nums], dtype=np.float64)
    tgt = np.asarray([arm2_s4_ca[r] for r in arm2_s4_nums], dtype=np.float64)
    rot, trans, rmsd = w3.kabsch_align(mob, tgt)

    b_res_old = sorted({int(a["resnum"]) for a in b_atoms})
    b_remap = {old: idx for idx, old in enumerate(b_res_old, 1)}
    b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64) @ rot + trans

    lines: list[str] = []
    serial = 1
    for a in arm2_prot:
        lines.append(
            w10.format_pdb_line(serial, a["atom"], a["comp"], "A", int(a["resnum"]), a["xyz"], a["el"], record="ATOM")
        )
        serial += 1
    for a, xyz_new in zip(b_atoms, b_xyz):
        lines.append(
            w10.format_pdb_line(
                serial, a["atom"], a["comp"], "B", b_remap[int(a["resnum"])], xyz_new, a["el"], record="ATOM"
            )
        )
        serial += 1
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return float(rmsd)


def filter_and_dedup_colab_m2(
    rows: Sequence[Mapping[str, Any]],
    *,
    colab_dir: Path,
    max_shortlist: int = 40,
) -> list[dict[str, Any]]:
    """Keep `0/0/0` + `ala <= 0.25` + `full_bare_ok=1` + `directed_term_ok=1` + `glycan_clear_ok=1`, 1 per `parent_backbone_id`."""
    clean: list[dict[str, Any]] = []
    for r in rows:
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq:
            continue
        hyg = w10.count_seq_hygiene(seq)
        if hyg["hygiene_000_ok"] != 1 or hyg["ala_frac"] > 0.25:
            continue
        if _as_int(r.get("full_bare_ok")) != 1 or _as_int(r.get("directed_term_ok")) != 1:
            continue
        if r.get("glycan_clear_ok") not in (None, "") and _as_int(r.get("glycan_clear_ok")) != 1:
            continue
        pdb_p = _resolve_colab_pdb(r, colab_dir)
        rc = dict(r)
        glob_raw = r.get("globularity_ok")
        if glob_raw is not None and str(glob_raw).strip() != "":
            if int(float(glob_raw)) != 1:
                continue
        elif pdb_p is not None and pdb_p.exists():
            glob = cc.compute_globularity_metrics(cc.parse_struct_heavy_atoms(pdb_p), chain_id="B")
            if int(glob["globularity_ok"]) != 1:
                continue
            rc.update(glob)
        rc.update(hyg)
        rc["sequence"] = seq
        rc["struct_pdb"] = str(pdb_p) if pdb_p is not None else str(r.get("struct_pdb") or "")
        clean.append(rc)

    clean.sort(
        key=lambda x: (
            -_as_float(x.get("mpnn_conf")),
            _as_float(x.get("d_term_glycent"), 99.0),
            -_as_float(x.get("geodesic_n523")),
            str(x.get("design_id") or ""),
        )
    )
    by_bb: dict[str, dict[str, Any]] = {}
    for x in clean:
        bb = str(x.get("parent_backbone_id") or x.get("design_id") or "")
        if bb not in by_bb:
            by_bb[bb] = x
    return list(by_bb.values())[:max_shortlist]


def cmd_stage_s2_reglyco_cpu(args: argparse.Namespace) -> int:
    """CPU Worker: Filter Colab M2, project onto `arm2`, and run offline `ReGlyco v0.2.3` (`N624 >= 0.80`, `N523 >= 0.90`)."""
    run = Path(args.run)
    s2_dir = run / "s2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    colab_m2_dir = Path(args.colab_m2_dir)
    raw_rows = load_colab_merged_or_shards(colab_m2_dir, "m2_colab_merged.tsv", "*/m2_solmpnn.tsv")
    # Pre-filter up to 80 distinct backbones before ReGlyco so we still get <= 40 after N624/N523 gates
    cands = filter_and_dedup_colab_m2(raw_rows, colab_dir=colab_m2_dir, max_shortlist=int(args.max_reglyco_candidates))
    if not cands:
        w10.write_lineage_tsv(s2_dir / "m2_colab_reglyco.tsv", [])
        w10.write_lineage_tsv(s2_dir / "m2_colab_af3_shortlist.tsv", [])
        return 0

    arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    rg_pdbs = s2_dir / "reglyco_pdbs"
    rg_pdbs.mkdir(parents=True, exist_ok=True)
    prep_cands: list[dict[str, Any]] = []
    for r in cands:
        did = str(r["design_id"])
        src_p = Path(str(r["struct_pdb"]))
        if not src_p.exists():
            continue
        arm2_pdb = rg_pdbs / f"{did}_arm2.pdb"
        if not arm2_pdb.exists():
            project_m2_crop_binder_to_arm2(src_p, arm2_atoms, arm2_pdb)
        rc = dict(r)
        rc["arm2_complex_pdb"] = str(arm2_pdb)
        prep_cands.append(rc)

    a3g3f_id = "G89637WE"
    if Path(args.reglyco_glycans).exists():
        for ln in Path(args.reglyco_glycans).read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.startswith("#"):
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[0].strip() == "main":
                    a3g3f_id = parts[1].strip()
                    break
    rg_dir = s2_dir / "reglyco_out"
    rg_dir.mkdir(parents=True, exist_ok=True)
    rg_glycans = rg_dir / "a3g3f_only.tsv"
    rg_glycans.write_text(f"A3G3F\t{a3g3f_id}\n", encoding="utf-8")

    def _run_site(site_str: str, out_tsv: Path, work_sub: Path) -> dict[str, dict[str, str]]:
        if prep_cands and not out_tsv.exists():
            cmd = [sys.executable, str(DESIGN_DIR / "reglyco_score.py"), "--reglyco", args.reglyco_bin]
            for rec in prep_cands:
                cmd.extend(["--complex", f"{rec['design_id']}={rec['arm2_complex_pdb']}"])
            cmd.extend(
                [
                    "--glycans", str(rg_glycans), "--auto-uniprot-624", "--site", site_str,
                    "--frames", "100", "--seeds", "1", "--cache", args.reglyco_cache,
                    "--workdir", str(work_sub), "--out", str(out_tsv), "--jobs", str(args.jobs),
                ]
            )
            subprocess.run(cmd, check=True)
        return {str(rr["complex"]): rr for rr in gb.read_tsv(out_tsv)} if out_tsv.exists() else {}

    m_624 = _run_site("A:624", rg_dir / "scores_n624.tsv", rg_dir / "work_n624")
    m_523 = _run_site("A:523", rg_dir / "scores_n523.tsv", rg_dir / "work_n523")

    scored_rows: list[dict[str, Any]] = []
    for r in prep_cands:
        did = str(r["design_id"])
        r6 = m_624.get(did, {})
        r5 = m_523.get(did, {})
        acc6_w, acc6_wo = _as_float(r6.get("acc_with")), _as_float(r6.get("acc_without"))
        acc5_w, acc5_wo = _as_float(r5.get("acc_with")), _as_float(r5.get("acc_without"))
        ratio6 = (acc6_w / acc6_wo) if acc6_wo > 0 else 0.0
        ratio5 = (acc5_w / acc5_wo) if acc5_wo > 0 else 0.0
        n624_ok = int(ratio6 >= 0.80 and _as_float(r.get("min_dist_n624_nd2")) >= 8.0)
        n523_ok = int(ratio5 >= 0.90)
        scored_rows.append(
            {
                **r,
                "reglyco_n624_ratio": round(ratio6, 4),
                "reglyco_n523_ratio": round(ratio5, 4),
                "reglyco_n624_ok": n624_ok,
                "reglyco_n523_ok": n523_ok,
                "reglyco_both_ok": int(n624_ok == 1 and n523_ok == 1),
            }
        )
    scored_rows.sort(
        key=lambda x: (
            -int(x["reglyco_both_ok"]),
            -int(x["reglyco_n624_ok"]),
            -float(x["reglyco_n624_ratio"]),
            -float(x["reglyco_n523_ratio"]),
            -_as_float(x.get("mpnn_conf")),
        )
    )
    w10.write_lineage_tsv(s2_dir / "m2_colab_reglyco.tsv", scored_rows)
    shortlist = [x for x in scored_rows if int(x["reglyco_both_ok"]) == 1][: int(args.max_af3)]
    if len(shortlist) < int(args.max_af3):
        seen = {str(x["design_id"]) for x in shortlist}
        for x in scored_rows:
            if len(shortlist) >= int(args.max_af3):
                break
            if str(x["design_id"]) not in seen and int(x["reglyco_n624_ok"]) == 1:
                shortlist.append(x)
                seen.add(str(x["design_id"]))
    w10.write_lineage_tsv(s2_dir / "m2_colab_af3_shortlist.tsv", shortlist)
    LOG.info("stage_s2_reglyco_cpu: %d reglyco scored, %d shortlisted for AF3", len(scored_rows), len(shortlist))
    return 0


def cmd_stage_s2_af3(args: argparse.Namespace) -> int:
    """GPU Worker: Hot-JAX AF3 on `Sushi4`, `arm2`, and `homodimer` (`<= 40` M2) -> top `<= 4` WT leads."""
    run = Path(args.run)
    s2_dir = run / "s2"
    rows = gb.read_tsv(s2_dir / "m2_colab_af3_shortlist.tsv") if (s2_dir / "m2_colab_af3_shortlist.tsv").exists() else []
    if not rows:
        w10.write_lineage_tsv(s2_dir / "m2_colab_af3.tsv", [])
        w10.write_lineage_tsv(s2_dir / "m2_colab_wt_leads.tsv", [])
        return 0

    ref_arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = _extract_chain_seq_from_atoms(ref_arm2_atoms, "A")
    sushi4_seq = arm2_seq[w10.ARM2_S4_RANGE[0] - 1 : w10.ARM2_S4_RANGE[1]]
    msa_path = Path(args.msa_json) if args.msa_json and Path(args.msa_json).exists() else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_path, arm2_seq) if msa_path else None
    msa_s4 = hall_pred.extract_msa_fields(msa_path, sushi4_seq) if msa_path else None

    af3_root = s2_dir / "af3_out"
    af3_root.mkdir(parents=True, exist_ok=True)
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PROD_AF3_BUCKETS,
    )

    out_rows: list[dict[str, Any]] = []
    for r in rows:
        did = str(r["design_id"])
        b_seq = str(r["sequence"]).strip().upper()
        ref_pdb = Path(str(r.get("arm2_complex_pdb") or r.get("struct_pdb") or ""))

        def _pred(jname: str, payload: dict[str, Any]) -> tuple[Path, dict[str, Any], dict[str, Any]]:
            od = af3_root / jname
            if (od / f"{jname}_summary_confidences.json").exists():
                return hall_pred._read_af3_outputs(od, jname)
            return runner.predict_json(payload, od, jname)

        c_s4, s_s4, cf_s4 = _pred(
            f"{did}_sushi4".lower(),
            hall_pred.build_af3_glyco_json(
                name=f"{did}_sushi4".lower(), target_seq=sushi4_seq, target_n624_1based=624 - 573,
                glycoform=None, binder_seq=b_seq, target_msa_fields=msa_s4, seed=1,
            ),
        )
        m_s4 = w10.compute_m2_af3_metrics(cif_path=c_s4, summary=s_s4, confidences=cf_s4, ref_design_path=ref_pdb)

        c_a2, s_a2, cf_a2 = _pred(
            f"{did}_arm2".lower(),
            hall_pred.build_af3_glyco_json(
                name=f"{did}_arm2".lower(), target_seq=arm2_seq, target_n624_1based=w10.ARM2_N624_POS,
                glycoform=None, binder_seq=b_seq, target_msa_fields=msa_arm2, seed=1,
            ),
        )
        m_a2 = w10.compute_m2_af3_metrics(cif_path=c_a2, summary=s_a2, confidences=cf_a2, ref_design_path=ref_pdb)

        _, s_hd, _ = _pred(
            f"{did}_homodimer".lower(),
            w10.build_homodimer_af3_json(name=f"{did}_homodimer".lower(), binder_seq=b_seq, seed=1),
        )
        hd_iptm = round(float(s_hd.get("iptm") or 0.0), 4)

        s4_ok = m_s4["binder_RMSD"] != "" and float(m_s4["binder_RMSD"]) <= 2.0
        a2_ok = m_a2["binder_RMSD"] != "" and float(m_a2["binder_RMSD"]) <= 2.0
        af3_pass = int(
            float(m_s4["ipTM"]) >= 0.78 and float(m_s4["ipSAE"]) >= 0.45 and s4_ok
            and float(m_a2["ipTM"]) >= 0.78 and float(m_a2["ipSAE"]) >= 0.45 and a2_ok
            and hd_iptm < 0.25
        )
        out_rows.append(
            {
                **r,
                "oracle_seed": 1,
                "sushi4_ipTM": m_s4["ipTM"],
                "sushi4_ipSAE": m_s4["ipSAE"],
                "sushi4_binder_RMSD": m_s4["binder_RMSD"],
                "arm2_ipTM": m_a2["ipTM"],
                "arm2_ipSAE": m_a2["ipSAE"],
                "arm2_binder_RMSD": m_a2["binder_RMSD"],
                "arm2_binder_pLDDT": m_a2["binder_pLDDT"],
                "homodimer_ipTM": hd_iptm,
                "arm2_af3_cif": str(c_a2),
                "m2_af3_pass": af3_pass,
            }
        )

    out_rows.sort(
        key=lambda x: (
            -int(x["m2_af3_pass"]),
            -_as_int(x.get("reglyco_both_ok")),
            -(float(x["arm2_ipTM"]) + float(x["sushi4_ipTM"])),
            float(x["homodimer_ipTM"]),
        )
    )
    w10.write_lineage_tsv(s2_dir / "m2_colab_af3.tsv", out_rows)

    leads: list[dict[str, Any]] = []
    seen_bb: set[str] = set()
    for r in out_rows:
        bb = str(r["parent_backbone_id"])
        if bb in seen_bb:
            continue
        seen_bb.add(bb)
        leads.append(r)
        if len(leads) >= int(args.max_wt_leads):
            break
    w10.write_lineage_tsv(s2_dir / "m2_colab_wt_leads.tsv", leads)
    LOG.info("stage_s2_af3: %d scored, %d distinct WT leads -> %s", len(out_rows), len(leads), s2_dir / "m2_colab_wt_leads.tsv")
    return 0


def cmd_stage_s2_ladder_prep(args: argparse.Namespace) -> int:
    """CPU Worker: Enumerate peripheral rim mutants + `R5_ctl` for top `<= 4` Colab WT M2 parents."""
    run = Path(args.run)
    lad_dir = run / "s2" / "ladder"
    lad_dir.mkdir(parents=True, exist_ok=True)
    leads_p = run / "s2" / "m2_colab_wt_leads.tsv"
    leads = gb.read_tsv(leads_p) if leads_p.exists() else []
    if not leads:
        w10.write_lineage_tsv(lad_dir / "ladder_candidates.tsv", [])
        return 0

    cand_rows: list[dict[str, Any]] = []
    for lead in leads:
        wt_id = str(lead["design_id"])
        bb_id = str(lead["parent_backbone_id"])
        wt_seq = str(lead["sequence"]).strip().upper()
        af3_cif = Path(lead["arm2_af3_cif"])

        ld_sub = lad_dir / wt_id
        cpx_pdb = ld_sub / "pdbs" / f"{wt_id}_AB.pdb"
        bnd_pdb = ld_sub / f"{wt_id}_binder.pdb"
        w10._write_renumbered_1based_pdb(af3_cif, cpx_pdb, bnd_pdb)

        cpx_atoms = w10.parse_struct_heavy_atoms(cpx_pdb)
        rim, core = w10.identify_m2_rim_and_core_residues(cpx_atoms, binder_chain="A", target_chain="B")
        cands = w10.build_ladder_candidates(wt_seq, rim, core_positions=core)

        mut_csv = ld_sub / "stabddg_mutations.csv"
        with mut_csv.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["#Pdb", "mutation"])
            for c in cands:
                if not c.get("is_r5_ctl") and c["stabddg_mut"]:
                    w.writerow([f"{wt_id}_AB_A_B", c["stabddg_mut"]])

        for c in cands:
            is_ctl = bool(c.get("is_r5_ctl"))
            cand_rows.append(
                {
                    **w10.make_lineage_fields(
                        module_role="M2",
                        parent_backbone_id=bb_id,
                        sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id,
                        ladder_rung="R5_ctl" if is_ctl else "CAND",
                        mutation_set=c["mutation_set"],
                        oracle_seed=0,
                        seq=c["sequence"],
                    ),
                    "best_fusion_term": str(lead.get("best_fusion_term") or "N"),
                    "d_term_glycent": lead.get("d_term_glycent", ""),
                    "wt_af3_cif": str(af3_cif),
                    "cpx_1based_pdb": str(cpx_pdb),
                    "binder_1based_pdb": str(bnd_pdb),
                    "stabddg_mut": c["stabddg_mut"],
                    "n_mut": c["n_mut"],
                    "is_r5_ctl": int(is_ctl),
                    "sequence": c["sequence"],
                }
            )
    w10.write_lineage_tsv(lad_dir / "ladder_candidates.tsv", cand_rows)
    return 0


def cmd_stage_s2_ladder_tmol(args: argparse.Namespace) -> int:
    """`env rfd4`: Score S2 ladder mutants with `tmol 0.2.0` (`pack_shell` + `relax_shell` + `score_block_pair`)."""
    # Delegate directly to w10's tmol scorer via lightweight proxy layout if needed
    run = Path(args.run)
    proxy_m2 = run / "s2"
    lad_dir = proxy_m2 / "ladder"
    if not (lad_dir / "ladder_candidates.tsv").exists() or not gb.read_tsv(lad_dir / "ladder_candidates.tsv"):
        w10.write_lineage_tsv(lad_dir / "tmol_ladder.tsv", [])
        return 0
    # Create temporary symlink run/s2_proxy/m2 -> run/s2 only if not existing so w10.cmd_stage_m2_ladder_tmol works directly
    proxy_root = run / "_s2_w10_proxy"
    proxy_root.mkdir(parents=True, exist_ok=True)
    m2_link = proxy_root / "m2"
    if not m2_link.exists():
        m2_link.symlink_to(proxy_m2.resolve())
    return w10.cmd_stage_m2_ladder_tmol(argparse.Namespace(run=str(proxy_root)))


def cmd_stage_s2_ladder_select_and_af3(args: argparse.Namespace) -> int:
    """Merge `StaB-ddG` + `ThermoMPNN-D` + `tmol` under fold gate (`<= +0.5/+1.0`), pick `R0..R4 + R5_ctl`, AF3 pose check."""
    run = Path(args.run)
    s2_dir = run / "s2"
    lad_dir = s2_dir / "ladder"
    leads = gb.read_tsv(s2_dir / "m2_colab_wt_leads.tsv") if (s2_dir / "m2_colab_wt_leads.tsv").exists() else []
    cands = gb.read_tsv(lad_dir / "ladder_candidates.tsv") if (lad_dir / "ladder_candidates.tsv").exists() else []
    if not leads or not cands:
        w10.write_lineage_tsv(lad_dir / "m2_colab_ladder_all_muts.tsv", [])
        w10.write_lineage_tsv(lad_dir / "m2_colab_ladder.tsv", [])
        return 0

    tmol_rows = gb.read_tsv(lad_dir / "tmol_ladder.tsv") if (lad_dir / "tmol_ladder.tsv").exists() else []
    tmol_map = {(r["parent_wt_id"], r["mutation_set"]): float(r["tmol_delta_dE_bind"]) for r in tmol_rows}

    ref_arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    arm2_seq = _extract_chain_seq_from_atoms(ref_arm2_atoms, "A")
    msa_path = Path(args.msa_json) if args.msa_json and Path(args.msa_json).exists() else None
    msa_arm2 = hall_pred.extract_msa_fields(msa_path, arm2_seq) if msa_path else None

    af3_root = lad_dir / "af3_pose"
    af3_root.mkdir(parents=True, exist_ok=True)
    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PROD_AF3_BUCKETS,
    )

    all_scored_muts: list[dict[str, Any]] = []
    ladder_final: list[dict[str, Any]] = []
    for lead in leads:
        wt_id = str(lead["design_id"])
        bb_id = str(lead["parent_backbone_id"])
        wt_seq = str(lead["sequence"]).strip().upper()
        wt_cif = Path(lead["arm2_af3_cif"])
        best_term = str(lead.get("best_fusion_term") or "N")

        tm_csv = lad_dir / wt_id / f"{wt_id}_thermompnn.csv"
        tm_map = w10.parse_thermompnn_single_csv(tm_csv) if tm_csv.exists() else {}
        sd_csv = lad_dir / wt_id / "stabddg_out" / "stabddg.csv"
        sd_rows = w10.parse_stabddg_output_csv(sd_csv) if sd_csv.exists() else []
        sd_map = {r["mutation_key"]: r for r in sd_rows}

        scored: list[dict[str, Any]] = []
        r5_ctl: dict[str, Any] | None = None
        for c in [x for x in cands if str(x["parent_wt_id"]) == wt_id]:
            if int(c.get("is_r5_ctl") or 0) == 1:
                r5_ctl = dict(c)
                continue
            mset = str(c["mutation_set"])
            mut_parts = [m for m in mset.split(",") if m]
            ddg_vals: list[float] = []
            for mp in mut_parts:
                m = re.match(r"^([A-Z])(\d+)([A-Z])$", mp)
                if m:
                    val = tm_map.get((int(m.group(2)), m.group(3)))
                    if val is not None:
                        ddg_vals.append(val)
            ddg_fold = round(sum(ddg_vals), 4) if len(ddg_vals) == len(mut_parts) else 0.0
            sd = sd_map.get(str(c["stabddg_mut"]), {"stabddg_mean": 0.0, "stabddg_sd": 0.0})
            scored.append(
                {
                    **c,
                    "thermompnn_ddg_fold": ddg_fold,
                    "stabddg_mean": sd["stabddg_mean"],
                    "stabddg_sd": sd["stabddg_sd"],
                    "tmol_delta_dE_bind": tmol_map.get((wt_id, mset), 0.0),
                }
            )
        all_scored_muts.extend(scored)
        selected_r1_r4 = w10.select_five_rung_representatives(scored)

        reps: list[dict[str, Any]] = [
            {
                **w10.make_lineage_fields(
                    module_role="M2", parent_backbone_id=bb_id, sequence_track="soluble_mpnn",
                    parent_wt_id=wt_id, ladder_rung="R0", mutation_set="WT", oracle_seed=1, seq=wt_seq,
                ),
                "design_id": f"{wt_id}_R0",
                "best_fusion_term": best_term,
                "sequence": wt_seq,
                "stabddg_mean": 0.0,
                "stabddg_sd": 0.0,
                "thermompnn_ddg_fold": 0.0,
                "tmol_delta_dE_bind": 0.0,
                "rung_target_lo": 0.0,
                "rung_target_hi": 0.0,
                "rung_in_target_bin": 1,
            }
        ]
        for sr in selected_r1_r4:
            rung = str(sr["ladder_rung"])
            reps.append(
                {
                    **sr,
                    **w10.make_lineage_fields(
                        module_role="M2", parent_backbone_id=bb_id, sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id, ladder_rung=rung, mutation_set=sr["mutation_set"],
                        oracle_seed=1, seq=sr["sequence"],
                    ),
                    "design_id": f"{wt_id}_{rung}",
                    "best_fusion_term": best_term,
                    "d_term_glycent": lead.get("d_term_glycent", ""),
                }
            )
        if r5_ctl is not None:
            reps.append(
                {
                    **r5_ctl,
                    **w10.make_lineage_fields(
                        module_role="M2", parent_backbone_id=bb_id, sequence_track="soluble_mpnn",
                        parent_wt_id=wt_id, ladder_rung="R5_ctl", mutation_set=r5_ctl["mutation_set"],
                        oracle_seed=1, seq=r5_ctl["sequence"],
                    ),
                    "design_id": f"{wt_id}_R5_ctl",
                    "best_fusion_term": best_term,
                    "d_term_glycent": lead.get("d_term_glycent", ""),
                    "stabddg_mean": "", "stabddg_sd": "", "thermompnn_ddg_fold": "", "tmol_delta_dE_bind": "",
                    "rung_target_lo": "", "rung_target_hi": "", "rung_in_target_bin": "",
                }
            )

        for rep in reps:
            if rep["ladder_rung"] == "R0":
                rep["af3_pose_rmsd_to_wt"] = 0.0
                rep["af3_pose_preserved_ok"] = 1
                rep["af3_pose_ipTM"] = lead.get("arm2_ipTM", "")
                ladder_final.append(rep)
                continue
            jn = str(rep["design_id"]).lower()
            od = af3_root / jn
            if (od / f"{jn}_summary_confidences.json").exists():
                cif_p, summ, conf = hall_pred._read_af3_outputs(od, jn)
            else:
                pl = hall_pred.build_af3_glyco_json(
                    name=jn, target_seq=arm2_seq, target_n624_1based=w10.ARM2_N624_POS,
                    glycoform=None, binder_seq=rep["sequence"], target_msa_fields=msa_arm2, seed=1,
                )
                cif_p, summ, conf = runner.predict_json(pl, od, jn)
            met = w10.compute_m2_af3_metrics(cif_path=cif_p, summary=summ, confidences=conf, ref_design_path=wt_cif)
            rmsd = met["binder_RMSD"]
            pose_ok = int(rmsd != "" and float(rmsd) <= 1.5) if rep["ladder_rung"] != "R5_ctl" else int(float(met["ipTM"]) < 0.35)
            rep["af3_pose_rmsd_to_wt"] = rmsd
            rep["af3_pose_preserved_ok"] = pose_ok
            rep["af3_pose_ipTM"] = met["ipTM"]
            ladder_final.append(rep)

    w10.write_lineage_tsv(lad_dir / "m2_colab_ladder_all_muts.tsv", all_scored_muts)
    w10.write_lineage_tsv(lad_dir / "m2_colab_ladder.tsv", ladder_final)
    LOG.info("stage_s2_ladder_select_and_af3 wrote %d all_muts & %d rung rows", len(all_scored_muts), len(ladder_final))
    return 0


# ---------------- Stage S3: Ternary Single-Chain Heterobivalent Fusions ----------------
def make_scrambled_m1_control(seq: str, seed_tag: str) -> str:
    """Deterministic `0 Cys / 0 Pro / 0 sequon` scrambled non-binding M1 negative control sequence."""
    chars = list(seq.strip().upper())
    rng = np.random.default_rng(zlib.crc32(seed_tag.encode()) & 0xFFFFFFFF)
    for _ in range(64):
        perm = "".join(chars[i] for i in rng.permutation(len(chars)))
        if w10.count_seq_hygiene(perm)["hygiene_000_ok"] == 1 and perm != seq:
            return perm
    # Fallback: reverse + purge any accidental sequon by swapping S/T with A if needed
    rev = list(reversed(chars))
    for i in range(len(rev) - 2):
        if rev[i] == "N" and rev[i + 2] in ("S", "T"):
            rev[i] = "Q"
    return "".join(rev)


def assemble_directed_fusion_sequence(
    *,
    m2_seq: str,
    m1_seq: str,
    linker_seq: str,
    best_fusion_term: str,
    is_wt_lectin: bool = False,
    append_his6: bool = False,
) -> dict[str, Any]:
    """Assemble `M2-Linker-M1` (`best_fusion_term=='C'`) or `M1-Linker-M2` (`best_fusion_term=='N'`) with exact residue spans."""
    term = str(best_fusion_term).strip().upper()
    if term not in ("N", "C"):
        raise ValueError(f"Expected best_fusion_term in ('N', 'C'), got {best_fusion_term!r}")
    m2 = m2_seq.strip().upper()
    m1 = m1_seq.strip().upper()
    lnk = linker_seq.strip().upper()

    # Always verify 0/0/0 on M2 + Linker individually, and on full sequence for de novo
    for label, part in (("M2", m2), ("Linker", lnk)):
        h = w10.count_seq_hygiene(part)
        if h["hygiene_000_ok"] != 1:
            raise ValueError(f"{label} violates 0/0/0 hygiene: {h}")

    if term == "C":
        core_seq = m2 + lnk + m1
        m2_range = (1, len(m2))
        lnk_range = (len(m2) + 1, len(m2) + len(lnk))
        m1_range = (len(m2) + len(lnk) + 1, len(core_seq))
        topology = "M2-Linker-M1"
    else:
        core_seq = m1 + lnk + m2
        m1_range = (1, len(m1))
        lnk_range = (len(m1) + 1, len(m1) + len(lnk))
        m2_range = (len(m1) + len(lnk) + 1, len(core_seq))
        topology = "M1-Linker-M2"

    full_seq = core_seq + (HIS6_TAG_SEQ if append_his6 else "")
    hyg = w10.count_seq_hygiene(full_seq)
    if hyg["cys_cnt"] != 0:
        raise ValueError(f"Fusion violates cys_cnt == 0: {hyg}")
    if not is_wt_lectin and hyg["hygiene_000_ok"] != 1:
        raise ValueError(f"De novo fusion violates 0 Cys / 0 Pro / 0 sequon: {hyg}")

    return {
        "sequence": full_seq,
        "core_seq": core_seq,
        "topology": topology,
        "best_fusion_term": term,
        "m2_start": m2_range[0],
        "m2_end": m2_range[1],
        "linker_start": lnk_range[0],
        "linker_end": lnk_range[1],
        "m1_start": m1_range[0],
        "m1_end": m1_range[1],
        "has_his6": int(append_his6),
        **hyg,
    }


def compute_apo_intra_domain_contacts(
    cif_path: Path,
    *,
    m2_range: tuple[int, int],
    m1_range: tuple[int, int],
    chain_id: str = "B",
    cutoff: float = 4.5,
) -> dict[str, Any]:
    """Count M2-to-M1 heavy-atom pairs `<= cutoff` A in apo AF3 fusion (`<= 10` passes non-collapse)."""
    atoms = w10.parse_struct_heavy_atoms(cif_path)
    b_atoms = [a for a in atoms if str(a["chain"]) == chain_id and str(a["group"] or "ATOM") == "ATOM"]
    m2_xyz = np.asarray(
        [a["xyz"] for a in b_atoms if m2_range[0] <= int(a["resnum"]) <= m2_range[1]],
        dtype=np.float64,
    )
    m1_xyz = np.asarray(
        [a["xyz"] for a in b_atoms if m1_range[0] <= int(a["resnum"]) <= m1_range[1]],
        dtype=np.float64,
    )
    if len(m2_xyz) == 0 or len(m1_xyz) == 0:
        return {"apo_intra_domain_contacts": 0, "apo_noncollapse_ok": 1}
    dm = np.linalg.norm(m2_xyz[:, None, :] - m1_xyz[None, :, :], axis=-1)
    n_contacts = int(np.sum(dm <= float(cutoff)))
    return {
        "apo_intra_domain_contacts": n_contacts,
        "apo_noncollapse_ok": int(n_contacts <= 10),
    }


def score_ternary_dual_structure(
    cif_path: Path,
    *,
    m2_range: tuple[int, int],
    m1_range: tuple[int, int],
    full_bare_atoms: Sequence[Mapping[str, Any]],
    binder_chain: str = "B",
    target_chain: str = "A",
    cutoff: float = 4.5,
) -> dict[str, Any]:
    """Score M2->Sushi4, M1->N624_A3G3F, N523_A3G3F off-target, CTLD contacts, and 994-aa `full_bare` clashes."""
    atoms = w10.parse_struct_heavy_atoms(cif_path)
    b_atoms = [a for a in atoms if str(a["chain"]) == binder_chain and str(a["group"] or "ATOM") == "ATOM"]
    a_atoms = [a for a in atoms if str(a["chain"]) == target_chain and str(a["group"] or "ATOM") == "ATOM"]

    m2_xyz = np.asarray([a["xyz"] for a in b_atoms if m2_range[0] <= int(a["resnum"]) <= m2_range[1]], dtype=np.float64)
    m1_xyz = np.asarray([a["xyz"] for a in b_atoms if m1_range[0] <= int(a["resnum"]) <= m1_range[1]], dtype=np.float64)
    all_b_xyz = np.asarray([a["xyz"] for a in b_atoms], dtype=np.float64)
    a_prot_xyz = np.asarray([a["xyz"] for a in a_atoms], dtype=np.float64)

    s4_xyz = np.asarray(
        [a["xyz"] for a in a_atoms if w10.ARM2_S4_RANGE[0] <= int(a["resnum"]) <= w10.ARM2_S4_RANGE[1]],
        dtype=np.float64,
    )
    ctld_xyz = np.asarray(
        [a["xyz"] for a in a_atoms if w8.ARM2_CTLD_RANGE[0] <= int(a["resnum"]) <= w8.ARM2_CTLD_RANGE[1]],
        dtype=np.float64,
    )
    n523_xyz = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in w9.N523_CHAINS], dtype=np.float64)
    n624_xyz = np.asarray([a["xyz"] for a in atoms if str(a["chain"]) in w9.N624_CHAINS], dtype=np.float64)

    def _pair_hits(p1: np.ndarray, p2: np.ndarray, cut: float) -> int:
        if len(p1) == 0 or len(p2) == 0:
            return 0
        dm = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=-1)
        return int(np.sum(dm.min(axis=1) <= float(cut)))

    m2_s4_c45 = _pair_hits(m2_xyz, s4_xyz, cutoff)
    m1_n624_c45 = _pair_hits(m1_xyz, n624_xyz, cutoff)
    m1_prot_c45 = _pair_hits(m1_xyz, a_prot_xyz, cutoff)
    fus_n523_c45 = _pair_hits(all_b_xyz, n523_xyz, cutoff)
    fus_ctld_c45 = _pair_hits(all_b_xyz, ctld_xyz, cutoff)

    # Project onto 994-aa full_bare_model.cif via Sushi4 alignment (139..201 -> 549..611)
    a_ca = {int(a["resnum"]): a["xyz"] for a in a_atoms if str(a["atom"]).strip() == "CA"}
    fb_ca = {
        int(a["resnum"]): a["xyz"]
        for a in full_bare_atoms
        if str(a["chain"]) == "A" and str(a["atom"]).strip() == "CA"
    }
    s4_nums = list(range(w10.ARM2_S4_RANGE[0], w10.ARM2_S4_RANGE[1] + 1))
    fb_s4_nums = [w10.FULL_BARE_S4_START + i for i in range(len(s4_nums))]
    common_pairs = [(r_a, r_f) for r_a, r_f in zip(s4_nums, fb_s4_nums) if r_a in a_ca and r_f in fb_ca]
    fb_clash_3a = 999
    if common_pairs and len(all_b_xyz):
        rot, trans, _ = w3.kabsch_align(
            np.asarray([a_ca[p[0]] for p in common_pairs], dtype=np.float64),
            np.asarray([fb_ca[p[1]] for p in common_pairs], dtype=np.float64),
        )
        b_fb = all_b_xyz @ rot + trans
        fb_s4_set = set(fb_s4_nums)
        non_s4_fb = np.asarray(
            [a["xyz"] for a in full_bare_atoms if not (str(a["chain"]) == "A" and int(a["resnum"]) in fb_s4_set)],
            dtype=np.float64,
        )
        fb_clash_3a = int((np.linalg.norm(b_fb[:, None, :] - non_s4_fb[None, :, :], axis=-1) < 3.0).sum())

    dual_ok = int(m2_s4_c45 >= 15 and m1_n624_c45 >= 10 and fus_n523_c45 == 0 and fus_ctld_c45 == 0)
    return {
        "m2_sushi4_c45": m2_s4_c45,
        "m1_n624_gly_c45": m1_n624_c45,
        "m1_prot_c45": m1_prot_c45,
        "fusion_n523_gly_c45": fus_n523_c45,
        "fusion_ctld_c45": fus_ctld_c45,
        "full_bare_clash_3A": fb_clash_3a,
        "full_bare_0clash_ok": int(fb_clash_3a == 0),
        "dual_engagement_ok": dual_ok,
    }


def select_adaptive_linkers(d_term_glycent: float | str | None) -> tuple[tuple[str, str], ...]:
    """Choose 3-band adaptive `0 C/P/seq` linker pair from M2 terminus-to-glycan distance (`<=16`, `16-24`, `>24 A`)."""
    dist = _as_float(d_term_glycent, 0.0) if d_term_glycent not in (None, "") else 0.0
    if dist > 24.0:
        linkers = ADAPTIVE_LINKER_LONG
    elif 0.0 < dist <= 16.0:
        linkers = ADAPTIVE_LINKER_TIGHT
    else:
        linkers = ADAPTIVE_LINKER_SHORT
    for lid, lseq in linkers:
        hyg = w10.count_seq_hygiene(lseq)
        if hyg["hygiene_000_ok"] != 1:
            raise ValueError(f"Adaptive linker {lid} ({lseq}) violates 0/0/0 hygiene: {hyg}")
    return linkers


def compute_linker_stretch_frac(
    cif_path: Path,
    *,
    linker_start: int,
    linker_end: int,
    chain_id: str = "B",
) -> float:
    """Measure `||CA(linker_end) - CA(linker_start)|| / (3.5 * max(1, linker_end - linker_start + 1))` (0.0 if missing)."""
    atoms = w10.parse_struct_heavy_atoms(cif_path)
    ca_map = {
        int(a["resnum"]): np.asarray(a["xyz"], dtype=np.float64)
        for a in atoms
        if str(a["chain"]) == chain_id
        and str(a["group"] or "ATOM") == "ATOM"
        and str(a["atom"]).strip() == "CA"
    }
    s_idx = int(linker_start)
    e_idx = int(linker_end)
    if s_idx not in ca_map or e_idx not in ca_map:
        return 0.0
    dist = float(np.linalg.norm(ca_map[e_idx] - ca_map[s_idx]))
    denom = 3.5 * max(1, e_idx - s_idx + 1)
    return float(dist / denom)


def decide_next_linker_length(
    cur_len: int,
    eval_metrics: Mapping[str, Any],
    visited_lengths: Sequence[int] | set[int],
    *,
    min_len: int = 4,
    max_len: int = 16,
) -> tuple[int | None, str]:
    """Deterministic `±2 aa` closed-loop linker length controller respecting `[min_len, max_len]` and visited lengths."""
    visited_set = {int(v) for v in visited_lengths}
    if int(eval_metrics.get("fusion_n523_gly_c45", 0)) > 0:
        target, reason = int(cur_len) - 2, "shrink_n523_roam"
    elif int(eval_metrics.get("apo_intra_domain_contacts", 0)) > 10:
        target, reason = int(cur_len) + 2, "grow_apo_collapse"
    elif int(eval_metrics.get("dual_engagement_ok", 0)) == 0 or float(eval_metrics.get("stretch_frac", 0.0)) > 0.85:
        target, reason = int(cur_len) + 2, "grow_strain_or_unengaged"
    else:
        target, reason = int(cur_len) - 2, "probe_tighter_avidity"

    if target < int(min_len) or target > int(max_len) or target in visited_set:
        return (None, "converged")
    return (target, reason)


def select_m1_s3_winners(
    m1_pool: Sequence[Mapping[str, Any]],
    *,
    max_winners: int = 4,
    min_pos_iptm: float = 0.75,
) -> list[dict[str, Any]]:
    """Rank clean `graft_pass=1` M1 pool by `pos_ipTM_mean + 1.5*min(delta1,delta2)` with `pos_ipTM >= 0.75` floor."""
    clean: list[dict[str, Any]] = []
    for r in m1_pool:
        seq = str(r.get("sequence") or "").strip().upper()
        if not seq:
            continue
        if w10.count_seq_hygiene(seq)["hygiene_000_ok"] != 1 or _as_int(r.get("graft_pass")) != 1:
            continue
        rc = dict(r)
        rc["specificity_score"] = round(m1_specificity_score(rc), 4)
        clean.append(rc)

    # Deduplicate by parent_backbone_id keeping highest specificity_score
    clean.sort(
        key=lambda x: (
            -float(x["specificity_score"]),
            -_as_float(x.get("pos_ipTM_mean") if x.get("pos_ipTM_mean") not in (None, "") else x.get("pos_ipTM")),
            str(x.get("design_id") or ""),
        )
    )
    by_bb: dict[str, dict[str, Any]] = {}
    for r in clean:
        bb = str(r.get("parent_backbone_id") or r.get("design_id") or "")
        if bb not in by_bb:
            by_bb[bb] = r
    unique_cands = list(by_bb.values())

    qualified = [
        r for r in unique_cands
        if _as_float(r.get("pos_ipTM_mean") if r.get("pos_ipTM_mean") not in (None, "") else r.get("pos_ipTM")) >= float(min_pos_iptm)
    ]
    remainder = [r for r in unique_cands if r not in qualified]
    return (qualified + remainder)[:max_winners]


def load_stage_s3_m1_pool(run: Path, m1_v3_tsv: str = "") -> list[dict[str, Any]]:
    """Load M1 pool for Stage S3, preferring M1 v3 NTF2 polished winners when present and non-empty."""
    if m1_v3_tsv:
        v3_path = Path(m1_v3_tsv)
        if v3_path.exists():
            v3_rows = gb.read_tsv(v3_path)
            if len(v3_rows) >= 1:
                normalized: list[dict[str, Any]] = []
                for r in v3_rows:
                    nr = dict(r)
                    nr["graft_pass"] = r.get("graft_pass") if r.get("graft_pass") not in (None, "") else "1"
                    nr["pos_ipTM_mean"] = (
                        r.get("pos_ipTM_mean")
                        if r.get("pos_ipTM_mean") not in (None, "")
                        else (r.get("pos_ipTM") if r.get("pos_ipTM") not in (None, "") else "")
                    )
                    nr["delta_vs_neg1_mean"] = (
                        r.get("delta_vs_neg1_mean")
                        if r.get("delta_vs_neg1_mean") not in (None, "")
                        else (r.get("delta_vs_neg1") if r.get("delta_vs_neg1") not in (None, "") else "")
                    )
                    nr["delta_vs_neg2_mean"] = (
                        r.get("delta_vs_neg2_mean")
                        if r.get("delta_vs_neg2_mean") not in (None, "")
                        else (r.get("delta_vs_neg2") if r.get("delta_vs_neg2") not in (None, "") else "")
                    )
                    normalized.append(nr)
                LOG.info("Stage S3 M1 pool: loaded %d M1 v3 NTF2 rows from %s", len(normalized), v3_path)
                return normalized

    m1_pool: list[dict[str, Any]] = []
    for p in (
        run / "s1" / "m1_selective_3seed.tsv",
        run / "s1" / "m1_colab_champions_polished.tsv",
        run / "s0" / "m1_dryrun_polished.tsv",
    ):
        if p.exists():
            m1_pool.extend(dict(r) for r in gb.read_tsv(p))
    return m1_pool


def cmd_stage_s3(args: argparse.Namespace) -> int:
    """Stage S3: Assemble & AF3-verify single-chain heterobivalent fusions (`M1 + M2` + `WT_LECTIN-Gal3C-C173S` + `-ctl`)."""
    run = Path(args.run)
    s3_dir = run / "s3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gather M1 winners (prefer M1 v3 NTF2 polished TSV when present & non-empty; else legacy S1B/S1/S0 + WT_LECTIN-Gal3C-C173S)
    m1_pool = load_stage_s3_m1_pool(run, m1_v3_tsv=str(getattr(args, "m1_v3_tsv", "") or ""))
    m1_winners = select_m1_s3_winners(m1_pool, max_winners=int(args.max_m1_winners), min_pos_iptm=0.75)

    # Add WT_LECTIN-Gal3C-C173S (+ keep R186S ready for -ctl)
    wt_lec_p = run / "s0" / "wt_lectin_gal3c_af3.tsv"
    wt_lec_rows = gb.read_tsv(wt_lec_p) if wt_lec_p.exists() else []
    wt_lec_row = next((r for r in wt_lec_rows if r.get("design_id") == "WT_LECTIN-Gal3C-C173S"), None)
    if wt_lec_row is not None:
        m1_winners.append({**wt_lec_row, "target_option": "wt_lectin", "is_wt_lectin": 1})

    # 2. Gather calibrated R2 / R3 + R5_ctl M2 parents from S2 ladder (optional dry-run fallback)
    lad_paths = [run / "s2" / "ladder" / "m2_colab_ladder.tsv"]
    if int(args.allow_dryrun_fallback) == 1 and args.dryrun_dir:
        lad_paths.append(Path(args.dryrun_dir) / "m2" / "ladder" / "m2_ladder.tsv")
    lad_rows: list[dict[str, Any]] = []
    for lp in lad_paths:
        if lp.exists() and not lad_rows:
            lad_rows = gb.read_tsv(lp)

    by_wt_m2: dict[str, dict[str, dict[str, Any]]] = {}
    for r in lad_rows:
        wt_id = str(r.get("parent_wt_id") or "")
        rung = str(r.get("ladder_rung") or "")
        if wt_id and rung:
            by_wt_m2.setdefault(wt_id, {})[rung] = dict(r)

    m2_wt_meta: dict[str, tuple[str, Any]] = {}
    for mp in (
        run / "s2" / "m2_colab_wt_leads.tsv",
        Path(args.dryrun_dir) / "m2" / "m2_wt_leads.tsv",
        Path(args.dryrun_dir) / "m2" / "m2_gates.tsv",
    ):
        if mp.exists():
            for r in gb.read_tsv(mp):
                did_m = str(r.get("design_id") or r.get("parent_backbone_id") or "")
                if did_m and did_m not in m2_wt_meta:
                    m2_wt_meta[did_m] = (str(r.get("best_fusion_term") or "N"), r.get("d_term_glycent", ""))

    selected_m2: list[dict[str, Any]] = []
    for wt_id, rmap in list(by_wt_m2.items())[: int(args.max_m2_parents)]:
        meta_term, meta_dgly = m2_wt_meta.get(wt_id, ("N", ""))
        for rung in ("R2", "R3"):
            if rung in rmap:
                rr = dict(rmap[rung])
                rr["best_fusion_term"] = rr.get("best_fusion_term") or meta_term
                if rr.get("d_term_glycent") in (None, ""):
                    rr["d_term_glycent"] = meta_dgly
                rr["r5_ctl_row"] = rmap.get("R5_ctl")
                selected_m2.append(rr)

    if not m1_winners or not selected_m2:
        w10.write_lineage_tsv(s3_dir / "ternary_fusions_master.tsv", [])
        w10.write_lineage_tsv(s3_dir / "ternary_fusions_his6.tsv", [])
        return 0

    # 3. Assemble fusion constructs + matched -ctls (using adaptive linkers per M2 d_term_glycent)
    constructs: list[dict[str, Any]] = []
    seen_ctl_pairs: set[tuple[str, str, str]] = set()
    for m2 in selected_m2:
        m2_id = str(m2["design_id"])
        m2_wt = str(m2["parent_wt_id"])
        m2_bb = str(m2["parent_backbone_id"])
        best_term = str(m2.get("best_fusion_term") or "N")
        m2_dgly = m2.get("d_term_glycent", "")
        linkers = select_adaptive_linkers(m2_dgly)
        r5_row = m2.get("r5_ctl_row")
        for m1 in m1_winners:
            m1_id = str(m1["design_id"])
            is_wt_l = int(m1.get("is_wt_lectin") or 0) == 1
            for lnk_id, lnk_seq in linkers:
                fus = assemble_directed_fusion_sequence(
                    m2_seq=str(m2["sequence"]),
                    m1_seq=str(m1["sequence"]),
                    linker_seq=lnk_seq,
                    best_fusion_term=best_term,
                    is_wt_lectin=is_wt_l,
                    append_his6=False,
                )
                fid = f"{m2_id}__{lnk_id}__{m1_id}".replace("+", "_")
                constructs.append(
                    {
                        **w10.make_lineage_fields(
                            module_role="FUSION",
                            parent_backbone_id=f"{m2_bb}+{m1.get('parent_backbone_id', '')}",
                            sequence_track="wt_lectin_fusion" if is_wt_l else "heterobivalent_fusion",
                            parent_wt_id=m2_wt,
                            ladder_rung=str(m2["ladder_rung"]),
                            mutation_set=str(m2.get("mutation_set") or ""),
                            linker_id=lnk_id,
                            oracle_seed="1,2,3",
                            seq=fus["sequence"],
                        ),
                        **fus,
                        "design_id": fid,
                        "m2_id": m2_id,
                        "m1_id": m1_id,
                        "m2_d_term_glycent": m2_dgly,
                        "is_ctl": 0,
                        "is_wt_lectin": int(is_wt_l),
                    }
                )
        # Matched -ctl per (M2 parent, linker)
        if r5_row is not None:
            for lnk_id, lnk_seq in linkers:
                if wt_lec_row is not None and (m2_wt, lnk_id, "gal3c_ctl") not in seen_ctl_pairs:
                    seen_ctl_pairs.add((m2_wt, lnk_id, "gal3c_ctl"))
                    fus_c = assemble_directed_fusion_sequence(
                        m2_seq=str(r5_row["sequence"]),
                        m1_seq=GAL3C_C173S_R186S_SEQ,
                        linker_seq=lnk_seq,
                        best_fusion_term=best_term,
                        is_wt_lectin=True,
                        append_his6=False,
                    )
                    constructs.append(
                        {
                            **w10.make_lineage_fields(
                                module_role="FUSION_CTL",
                                parent_backbone_id=f"{m2_bb}+PDB_9GF1_LGALS3_113_250",
                                sequence_track="wt_lectin_control",
                                parent_wt_id=m2_wt,
                                ladder_rung="R5_ctl",
                                mutation_set=f"{r5_row.get('mutation_set', '')}+R186S",
                                linker_id=lnk_id,
                                oracle_seed="1,2,3",
                                seq=fus_c["sequence"],
                            ),
                            **fus_c,
                            "design_id": f"{m2_wt}_R5_ctl__{lnk_id}__WT_LECTIN-Gal3C-R186S",
                            "m2_id": f"{m2_wt}_R5_ctl",
                            "m1_id": "WT_LECTIN-Gal3C-C173S-R186S",
                            "is_ctl": 1,
                            "is_wt_lectin": 1,
                        }
                    )
                denovo_m1 = next((x for x in m1_winners if int(x.get("is_wt_lectin") or 0) == 0), None)
                if denovo_m1 is not None and (m2_wt, lnk_id, "denovo_ctl") not in seen_ctl_pairs:
                    seen_ctl_pairs.add((m2_wt, lnk_id, "denovo_ctl"))
                    scr_seq = make_scrambled_m1_control(str(denovo_m1["sequence"]), f"{m2_wt}_{lnk_id}")
                    fus_dc = assemble_directed_fusion_sequence(
                        m2_seq=str(r5_row["sequence"]),
                        m1_seq=scr_seq,
                        linker_seq=lnk_seq,
                        best_fusion_term=best_term,
                        is_wt_lectin=False,
                        append_his6=False,
                    )
                    constructs.append(
                        {
                            **w10.make_lineage_fields(
                                module_role="FUSION_CTL",
                                parent_backbone_id=f"{m2_bb}+SCRAMBLED_M1",
                                sequence_track="heterobivalent_control",
                                parent_wt_id=m2_wt,
                                ladder_rung="R5_ctl",
                                mutation_set=f"{r5_row.get('mutation_set', '')}+M1_SCRAMBLED",
                                linker_id=lnk_id,
                                oracle_seed="1,2,3",
                                seq=fus_dc["sequence"],
                            ),
                            **fus_dc,
                            "design_id": f"{m2_wt}_R5_ctl__{lnk_id}__M1_SCRAMBLED",
                            "m2_id": f"{m2_wt}_R5_ctl",
                            "m1_id": f"{denovo_m1['design_id']}_SCRAMBLED",
                            "is_ctl": 1,
                            "is_wt_lectin": 0,
                        }
                    )

    # 4. Run 4 AF3 checks
    ref_arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    full_bare_atoms = w10.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_seq = _extract_chain_seq_from_atoms(ref_arm2_atoms, "A")
    n523_pos = w9.find_n523_pos_in_arm2(arm2_seq, expected_pos=88)
    msa_path = Path(args.msa_json) if args.msa_json and Path(args.msa_json).exists() else None
    msa_cache = {("", arm2_seq): hall_pred.extract_msa_fields(msa_path, arm2_seq)} if msa_path else None

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=PROD_AF3_BUCKETS,
    )
    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())

    def _run_or_load(sub_dir: Path, jname: str, payload: dict[str, Any]) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        od = sub_dir / jname
        if (od / f"{jname}_summary_confidences.json").exists():
            return hall_pred._read_af3_outputs(od, jname)
        return runner.predict_json(payload, od, jname)

    master_rows: list[dict[str, Any]] = []
    his6_rows: list[dict[str, Any]] = []
    for c in constructs:
        did = str(c["design_id"])
        fseq = str(c["sequence"])
        m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
        m1_rng = (int(c["m1_start"]), int(c["m1_end"]))

        # (a) Apo non-collapse
        apo_pl = {
            "name": f"{did}_apo".lower(),
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": "B", "sequence": fseq, "unpairedMsa": f">B\n{fseq}\n", "pairedMsa": "", "templates": []}}],
        }
        cp_apo, _, cf_apo = _run_or_load(s3_dir / "af3_apo", f"{did}_apo".lower(), apo_pl)
        apo_m = compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
        apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)

        # (b) 3-seed arm2_dual(N523+A3G3F, N624+A3G3F) competition + full_bare clash
        d_iptms, d_m2s, d_m1s, d_n5s, d_ctlds, d_fbs, d_oks = [], [], [], [], [], [], []
        for sv in seeds:
            jn = f"{did}_dual_s{sv}".lower()
            pl_d = w9.build_arm2_dual_n523_n624_json(
                name=jn, arm2_seq=arm2_seq, n523_pos=n523_pos, binder_seq=fseq,
                n624_pos=w10.ARM2_N624_POS, msa_cache=msa_cache, seed=sv,
            )
            cp_d, sm_d, _ = _run_or_load(s3_dir / "af3_dual", jn, pl_d)
            sc = score_ternary_dual_structure(cp_d, m2_range=m2_rng, m1_range=m1_rng, full_bare_atoms=full_bare_atoms)
            ip = float(gb.extract_af3_chain_iptms(sm_d, bare=False)["glyco_ipTM"])
            d_iptms.append(ip)
            d_m2s.append(sc["m2_sushi4_c45"])
            d_m1s.append(sc["m1_n624_gly_c45"])
            d_n5s.append(sc["fusion_n523_gly_c45"])
            d_ctlds.append(sc["fusion_ctld_c45"])
            d_fbs.append(sc["full_bare_clash_3A"])
            d_oks.append(sc["dual_engagement_ok"])

        # (c) Bare arm2 cross-check
        jn_b = f"{did}_bare_arm2".lower()
        pl_b = hall_pred.build_af3_glyco_json(
            name=jn_b, target_seq=arm2_seq, target_n624_1based=w10.ARM2_N624_POS,
            glycoform=None, binder_seq=fseq, target_msa_fields=msa_cache[("", arm2_seq)] if msa_cache else None, seed=1,
        )
        cp_b, sm_b, _ = _run_or_load(s3_dir / "af3_bare_arm2", jn_b, pl_b)
        bare_iptm = round(float(gb.extract_af3_chain_iptms(sm_b, bare=True)["glyco_ipTM"]), 4)
        bare_sc = score_ternary_dual_structure(cp_b, m2_range=m2_rng, m1_range=m1_rng, full_bare_atoms=full_bare_atoms)

        dual_ok_rate = f"{sum(d_oks)}/{len(seeds)}"
        row_out = {
            **c,
            "apo_intra_domain_contacts": apo_m["apo_intra_domain_contacts"],
            "apo_noncollapse_ok": apo_m["apo_noncollapse_ok"],
            "apo_pLDDT": apo_plddt,
            "dual_iptm_mean": round(float(np.mean(d_iptms)), 4),
            "dual_iptm_std": round(float(np.std(d_iptms)), 4),
            "m2_sushi4_c45_mean": round(float(np.mean(d_m2s)), 2),
            "m1_n624_gly_c45_mean": round(float(np.mean(d_m1s)), 2),
            "fusion_n523_gly_c45_max": int(max(d_n5s)),
            "fusion_ctld_c45_max": int(max(d_ctlds)),
            "full_bare_clash_3A_max": int(max(d_fbs)),
            "full_bare_0clash_ok": int(max(d_fbs) == 0),
            "dual_engagement_wins": int(sum(d_oks)),
            "dual_engagement_rate": dual_ok_rate,
            "bare_arm2_iptm": bare_iptm,
            "bare_arm2_m2_sushi4_c45": bare_sc["m2_sushi4_c45"],
            "bare_arm2_m1_prot_c45": bare_sc["m1_prot_c45"],
            "glyco_over_bare_delta": round(float(np.mean(d_iptms)) - bare_iptm, 4),
        }
        master_rows.append(row_out)

    master_rows.sort(
        key=lambda x: (
            int(x["is_ctl"]),
            -int(x["dual_engagement_wins"]),
            -int(x["full_bare_0clash_ok"]),
            -int(x["apo_noncollapse_ok"]),
            -float(x["dual_iptm_mean"]),
        )
    )
    w10.write_lineage_tsv(s3_dir / "ternary_fusions_master.tsv", master_rows)

    # (d) His6-tagged verification on top active constructs + matched controls (seed=1 arm2_dual + full_bare clash)
    active_top = [x for x in master_rows if int(x["is_ctl"]) == 0][: int(args.max_his6_checks)]
    ctl_top = [x for x in master_rows if int(x["is_ctl"]) == 1][:2]
    for c in active_top + ctl_top:
        hseq = str(c["sequence"]) + HIS6_TAG_SEQ
        hyg_h = w10.count_seq_hygiene(hseq)
        if hyg_h["cys_cnt"] != 0 or (int(c["is_wt_lectin"]) == 0 and hyg_h["hygiene_000_ok"] != 1):
            LOG.warning("Skipping His6 check for %s due to junction hygiene: %s", c["design_id"], hyg_h)
            continue
        jn_h = f"{c['design_id']}_his6_dual_s1".lower()
        pl_h = w9.build_arm2_dual_n523_n624_json(
            name=jn_h, arm2_seq=arm2_seq, n523_pos=n523_pos, binder_seq=hseq,
            n624_pos=w10.ARM2_N624_POS, msa_cache=msa_cache, seed=1,
        )
        cp_h, sm_h, _ = _run_or_load(s3_dir / "af3_his6_dual", jn_h, pl_h)
        sc_h = score_ternary_dual_structure(
            cp_h, m2_range=(int(c["m2_start"]), int(c["m2_end"])),
            m1_range=(int(c["m1_start"]), int(c["m1_end"])),
            full_bare_atoms=full_bare_atoms,
        )
        his6_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role=str(c["module_role"]),
                    parent_backbone_id=str(c["parent_backbone_id"]),
                    sequence_track=str(c["sequence_track"]),
                    parent_wt_id=str(c["parent_wt_id"]),
                    ladder_rung=str(c["ladder_rung"]),
                    mutation_set=str(c["mutation_set"]),
                    linker_id=str(c["linker_id"]),
                    oracle_seed=1,
                    seq=hseq,
                ),
                "design_id": f"{c['design_id']}_His6",
                "base_design_id": c["design_id"],
                "is_ctl": c["is_ctl"],
                "sequence": hseq,
                "his6_dual_iptm": round(float(gb.extract_af3_chain_iptms(sm_h, bare=False)["glyco_ipTM"]), 4),
                **sc_h,
            }
        )
    w10.write_lineage_tsv(s3_dir / "ternary_fusions_his6.tsv", his6_rows)
    LOG.info("stage_s3 DONE: %d fusions + %d His6 checks", len(master_rows), len(his6_rows))
    return 0


def cmd_stage_report(args: argparse.Namespace) -> int:
    """Aggregate timings, stage counts, and summary JSON."""
    run = Path(args.run)
    timings = gb.read_tsv(run / "timings.tsv") if (run / "timings.tsv").exists() else []

    def _cnt(rel: str) -> int:
        p = run / rel
        return len(gb.read_tsv(p)) if p.exists() else 0

    summary = {
        "run_dir": str(run),
        "s0_m1_base_rows": _cnt("s0/m1_dryrun_leads_3seed.tsv"),
        "s0_m1_polished_rows": _cnt("s0/m1_dryrun_polished.tsv"),
        "s0_wt_lectin_rows": _cnt("s0/wt_lectin_gal3c_af3.tsv"),
        "s1_m1_shortlist_rows": _cnt("s1/m1_colab_shortlist.tsv"),
        "s1_m1_screen_rows": _cnt("s1/m1_colab_af3_screen.tsv"),
        "s1_m1_champions_polished": _cnt("s1/m1_colab_champions_polished.tsv"),
        "s1b_complexa_screen_rows": _cnt("s1/m1_complexa_af3_screen.tsv"),
        "s1b_selective_3seed_rows": _cnt("s1/m1_selective_3seed.tsv"),
        "s2_m2_reglyco_rows": _cnt("s2/m2_colab_reglyco.tsv"),
        "s2_m2_af3_rows": _cnt("s2/m2_colab_af3.tsv"),
        "s2_m2_wt_leads": _cnt("s2/m2_colab_wt_leads.tsv"),
        "s2_m2_ladder_rows": _cnt("s2/ladder/m2_colab_ladder.tsv"),
        "s3_ternary_fusions": _cnt("s3/ternary_fusions_master.tsv"),
        "s3_his6_checks": _cnt("s3/ternary_fusions_his6.tsv"),
        "timings": timings,
    }
    (run / "wave10_prod_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    stage_rows = [{"metric": k, "value": v} for k, v in summary.items() if k != "timings"]
    gb.write_tsv(run / "stage_summary.tsv", stage_rows)
    LOG.info("stage_report DONE -> %s", run / "wave10_prod_summary.json")
    return 0


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--run", default=DEFAULT_PROD_DIR)
        p.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
        p.add_argument("--full-bare-cif", default=w10.DEFAULT_FULL_BARE_CIF)
        p.add_argument("--msa-json", default=w10.DEFAULT_MSA_JSON)
        p.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)

    p_s0 = sub.add_parser("stage_s0")
    _add_common(p_s0)
    p_s0.add_argument("--dryrun-dir", default=DEFAULT_SERVER_DRYRUN_DIR)
    p_s0.add_argument("--polish-steps", type=int, default=25)
    p_s0.add_argument("--seeds", default="1,2,3")
    p_s0.add_argument("--wt-seeds", default="1,2,3")
    p_s0.set_defaults(func=cmd_stage_s0)

    p_s1 = sub.add_parser("stage_s1")
    _add_common(p_s1)
    p_s1.add_argument("--colab-m1-dir", default=DEFAULT_COLAB_M1_DIR)
    p_s1.add_argument("--max-shortlist", type=int, default=120)
    p_s1.add_argument("--max-champions", type=int, default=8)
    p_s1.add_argument("--polish-steps", type=int, default=25)
    p_s1.add_argument("--seeds", default="1,2,3")
    p_s1.set_defaults(func=cmd_stage_s1)

    p_s1b = sub.add_parser("stage_s1b_complexa")
    _add_common(p_s1b)
    p_s1b.add_argument("--colab-m1-dir", default=DEFAULT_COLAB_M1_DIR)
    p_s1b.add_argument("--max-shortlist", type=int, default=60)
    p_s1b.add_argument("--max-complexa", type=int, default=4)
    p_s1b.add_argument("--max-rfd4", type=int, default=4)
    p_s1b.add_argument("--seeds", default="1,2,3")
    p_s1b.set_defaults(func=cmd_stage_s1b_complexa)

    p_s2r = sub.add_parser("stage_s2_reglyco_cpu")
    _add_common(p_s2r)
    p_s2r.add_argument("--colab-m2-dir", default=DEFAULT_COLAB_M2_DIR)
    p_s2r.add_argument("--max-reglyco-candidates", type=int, default=80)
    p_s2r.add_argument("--max-af3", type=int, default=40)
    p_s2r.add_argument("--reglyco-bin", default=w10.DEFAULT_REGLYCO_BIN)
    p_s2r.add_argument("--reglyco-glycans", default=w10.DEFAULT_REGLYCO_GLYCANS)
    p_s2r.add_argument("--reglyco-cache", default=w10.DEFAULT_REGLYCO_CACHE)
    p_s2r.add_argument("--jobs", type=int, default=8)
    p_s2r.set_defaults(func=cmd_stage_s2_reglyco_cpu)

    p_s2a = sub.add_parser("stage_s2_af3")
    _add_common(p_s2a)
    p_s2a.add_argument("--max-wt-leads", type=int, default=4)
    p_s2a.set_defaults(func=cmd_stage_s2_af3)

    p_s2lp = sub.add_parser("stage_s2_ladder_prep")
    _add_common(p_s2lp)
    p_s2lp.set_defaults(func=cmd_stage_s2_ladder_prep)

    p_s2lt = sub.add_parser("stage_s2_ladder_tmol")
    _add_common(p_s2lt)
    p_s2lt.set_defaults(func=cmd_stage_s2_ladder_tmol)

    p_s2la = sub.add_parser("stage_s2_ladder_select_and_af3")
    _add_common(p_s2la)
    p_s2la.set_defaults(func=cmd_stage_s2_ladder_select_and_af3)

    p_s3 = sub.add_parser("stage_s3")
    _add_common(p_s3)
    p_s3.add_argument("--dryrun-dir", default=DEFAULT_SERVER_DRYRUN_DIR)
    p_s3.add_argument("--allow-dryrun-fallback", type=int, default=0)
    p_s3.add_argument("--m1-v3-tsv", default=DEFAULT_M1_V3_TSV)
    p_s3.add_argument("--max-m1-winners", type=int, default=4)
    p_s3.add_argument("--max-m2-parents", type=int, default=2)
    p_s3.add_argument("--max-his6-checks", type=int, default=4)
    p_s3.add_argument("--seeds", default="1,2,3")
    p_s3.set_defaults(func=cmd_stage_s3)

    p_rep = sub.add_parser("stage_report")
    _add_common(p_rep)
    p_rep.set_defaults(func=cmd_stage_report)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(name)s] %(message)s")
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    w10.seed_all(int(args.seed))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
