#!/usr/bin/env python3
"""Deterministic generator for Cut-Scar-Mitigated Sushi 4-5 (549..726, 8x SER) target FASTA, W10-05 masked MSA, and manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
from prep_wave11_optionC_stageC0 import audit_crop_cut_scars  # noqa: E402

DEFAULT_WT_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_unpaired_msa.json"
DEFAULT_WT_LECTIN_CIF = (
    REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0" / "wt_lectin-gal3c-de_g08_c08_full994_a3g3f_s1.cif"
)
DEFAULT_FULL_BARE_CIF = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders" / "inputs"

CROP_RANGE: tuple[int, int] = (549, 726)
# 8x SER boundary resurfacing mitigating Sushi4-5 (549..726) cut scars
MITIGATED_8SER_SPECS: tuple[tuple[int, int, str, str], ...] = (
    # (pos_1based_in_crop, full994_resid, wt_aa, mut_aa)
    (16, 564, "L", "S"),
    (21, 569, "I", "S"),
    (24, 572, "F", "S"),
    (25, 573, "Y", "S"),
    (75, 623, "Y", "S"),
    (151, 699, "Y", "S"),
    (152, 700, "Y", "S"),
    (178, 726, "V", "S"),
)
EXPECTED_DISULFIDES: tuple[tuple[int, int], ...] = (
    (551, 596),
    (582, 609),
    (615, 710),
    (695, 723),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_a3m_records(a3m_text: str) -> list[tuple[str, str]]:
    recs: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in a3m_text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if hdr is not None:
                recs.append((hdr, "".join(buf)))
            hdr, buf = ln, []
        else:
            buf.append(ln)
    if hdr is not None:
        recs.append((hdr, "".join(buf)))
    return recs


def _mask_a3m_homolog_columns(seq: str, mask_cols_1based: set[int], expected_aligned_len: int) -> str:
    """Mask 1-based aligned A3M columns to '-' while preserving lowercase A3M insertions."""
    out: list[str] = []
    col1 = 0
    for ch in seq:
        if ch.islower():
            out.append(ch)
        else:
            col1 += 1
            out.append("-" if col1 in mask_cols_1based else ch)
    if col1 != expected_aligned_len:
        raise ValueError(f"Aligned column count mismatch in A3M row: {col1} != {expected_aligned_len}")
    return "".join(out)


def _audit_internal_disulfides(
    cif_path: Path,
    *,
    crop_range: Sequence[int] = CROP_RANGE,
    target_chain: str = "A",
) -> dict[str, Any]:
    lo, hi = int(crop_range[0]), int(crop_range[1])
    cx = structure.load_structure(cif_path, target_chain=target_chain, binder_chain=target_chain)
    ch = cx.all_chains[target_chain]
    cys_sg: dict[int, np.ndarray] = {}
    for r_idx, (rn, rid) in enumerate(zip(ch.resnames, ch.resids)):
        if str(rn).upper() == "CYS":
            sg = ch._atom_coord(r_idx, "SG")
            if sg is not None:
                cys_sg[int(rid)] = sg

    in_crop = sorted(rid for rid in cys_sg if lo <= rid <= hi)
    pairs: list[list[int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    unpaired: list[int] = []
    broken_external: list[tuple[int, int, float]] = []

    for ri in in_crop:
        sg_i = cys_sg[ri]
        best_j: int | None = None
        best_d = 99.9
        for rj, sg_j in cys_sg.items():
            if rj == ri:
                continue
            d = float(np.linalg.norm(sg_i - sg_j))
            if d < best_d:
                best_d = d
                best_j = rj
        if best_j is None or best_d >= 3.0:
            unpaired.append(ri)
        elif not (lo <= best_j <= hi):
            broken_external.append((ri, best_j, round(best_d, 2)))
        else:
            pair = (min(ri, best_j), max(ri, best_j))
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                pairs.append([pair[0], pair[1]])

    return {
        "cys_in_crop": in_crop,
        "intact_disulfides": sorted(pairs),
        "n_unpaired_cys": len(unpaired) + len(broken_external),
        "unpaired_cys": unpaired,
        "broken_external_disulfides": broken_external,
    }


def generate_sushi4_5_8ser_target(
    *,
    wt_msa_json: Path = DEFAULT_WT_MSA_JSON,
    wt_lectin_cif: Path = DEFAULT_WT_LECTIN_CIF,
    full_bare_cif: Path = DEFAULT_FULL_BARE_CIF,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    """Generate 178-aa 8x SER FASTA, W10-05 masked AF3 unpaired MSA JSON, and verified manifest."""
    wt_payload = json.loads(wt_msa_json.read_text(encoding="utf-8"))
    wt_prot = wt_payload["sequences"][0]["protein"]
    wt_seq = str(wt_prot["sequence"]).strip().upper()
    if len(wt_seq) != 178:
        raise ValueError(f"Expected 178-aa WT Sushi 4-5 sequence, got {len(wt_seq)}")
    if wt_seq[50:53] != "NGT":
        raise ValueError(f"Expected N599/N624 NGT sequon at 1-based 51..53, got {wt_seq[50:53]!r}")

    seq_chars = list(wt_seq)
    mask_cols_1based: set[int] = set()
    mut_labels: list[str] = []
    for pos1, res994, exp_wt, mut_aa in MITIGATED_8SER_SPECS:
        obs_wt = seq_chars[pos1 - 1]
        if obs_wt != exp_wt:
            raise ValueError(f"WT residue mismatch at pos {pos1} (res {res994}): expected {exp_wt}, got {obs_wt}")
        seq_chars[pos1 - 1] = mut_aa
        mask_cols_1based.add(pos1)
        mut_labels.append(f"{exp_wt}{res994}{mut_aa}")
    ser_seq = "".join(seq_chars)
    if ser_seq[50:53] != "NGT":
        raise ValueError(f"Mutation perturbed N599/N624 sequon: {ser_seq[50:53]!r}")

    # Mask all homolog columns at mutated positions per W10-05
    recs = _parse_a3m_records(str(wt_prot["unpairedMsa"]))
    if not recs:
        raise ValueError(f"Empty unpairedMsa in {wt_msa_json}")
    q_hdr, q_seq = recs[0]
    if q_seq.strip().upper() != wt_seq:
        raise ValueError("WT MSA query row does not match protein sequence")

    masked_lines = [q_hdr, ser_seq]
    for hdr, h_seq in recs[1:]:
        masked_lines.append(hdr)
        masked_lines.append(_mask_a3m_homolog_columns(h_seq, mask_cols_1based, len(ser_seq)))
    masked_a3m = "\n".join(masked_lines) + "\n"

    # Verify 100% mask parity across every homolog row
    n_homologs = len(recs) - 1
    mask_fracs: dict[str, float] = {}
    for col1 in sorted(mask_cols_1based):
        hits = 0
        for h_seq in masked_lines[3::2]:
            aligned = [c for c in h_seq if not c.islower()]
            if aligned[col1 - 1] == "-":
                hits += 1
        frac = hits / max(1, n_homologs)
        if n_homologs > 0 and frac < 1.0:
            raise RuntimeError(f"Failed 100% MSA mask at col {col1}: {hits}/{n_homologs}")
        mask_fracs[str(col1)] = round(frac, 6)

    # Disulfide & cut-scar SASA audits
    ds_ref = full_bare_cif if full_bare_cif.exists() else wt_lectin_cif
    ds_audit = _audit_internal_disulfides(ds_ref, crop_range=CROP_RANGE)
    if ds_audit["n_unpaired_cys"] != 0:
        raise RuntimeError(f"Disulfide closure failed: {ds_audit}")
    if tuple(tuple(p) for p in ds_audit["intact_disulfides"]) != EXPECTED_DISULFIDES:
        raise RuntimeError(f"Unexpected disulfide topology: {ds_audit['intact_disulfides']}")

    wt_lectin_sasa: dict[str, Any] | None = None
    if wt_lectin_cif.exists():
        cx_wt = structure.load_structure(wt_lectin_cif, target_chain="A", binder_chain="B")
        wt_lectin_sasa = audit_crop_cut_scars(cx_wt.all_chains["A"], crop_range=CROP_RANGE)

    fb_sasa: dict[str, Any] | None = None
    if full_bare_cif.exists():
        cx_fb = structure.load_structure(full_bare_cif, target_chain="A", binder_chain="A")
        fb_sasa = audit_crop_cut_scars(cx_fb.all_chains["A"], crop_range=CROP_RANGE)

    primary_sasa = wt_lectin_sasa or fb_sasa
    if primary_sasa is None or not primary_sasa["cut_scar_gate_pass"]:
        raise RuntimeError(f"Cut-scar SASA audit failed: {primary_sasa}")

    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = out_dir / "sushi4_5_549_726_8ser_mature.fasta"
    msa_path = out_dir / "sushi4_5_549_726_8ser_unpaired_msa.json"
    manifest_path = out_dir / "sushi4_5_549_726_8ser_manifest.json"

    fasta_path.write_text(f">sushi4_5_549_726_8ser_mature\n{ser_seq}\n", encoding="utf-8")
    msa_payload = {
        "name": "sushi4_5_549_726_8ser_a3m",
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": ser_seq,
                    "unpairedMsa": masked_a3m,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }
    msa_path.write_text(json.dumps(msa_payload, indent=2) + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "crop_range": list(CROP_RANGE),
        "target_len": len(ser_seq),
        "n624_mature_res_599_pos_1based": 51,
        "sequon_at_pos51": ser_seq[50:53],
        "mutations": mut_labels,
        "resurfaced_positions_1based": sorted(mask_cols_1based),
        "resurfaced_full994_resids": [r[1] for r in MITIGATED_8SER_SPECS],
        "msa_masked_positions_1based": sorted(mask_cols_1based),
        "n_msa_rows": len(recs),
        "n_homolog_rows": n_homologs,
        "msa_mask_fraction_per_col": mask_fracs,
        "delta_hydrophobic_sasa_A2": float(primary_sasa["mitigated_delta_hyd_sasa_A2"]),
        "n_buried_hydrophobics": int(primary_sasa["mitigated_n_newly_exposed_buried_hyd"]),
        "full_bare_delta_hydrophobic_sasa_A2": float(fb_sasa["mitigated_delta_hyd_sasa_A2"]) if fb_sasa else None,
        "wt_lectin_delta_hydrophobic_sasa_A2": float(wt_lectin_sasa["mitigated_delta_hyd_sasa_A2"]) if wt_lectin_sasa else None,
        "n_unpaired_cys": int(ds_audit["n_unpaired_cys"]),
        "intact_disulfides": ds_audit["intact_disulfides"],
        "af3_token_math": {
            "target_tokens": 178,
            "a3g3f_glycan_tokens": 146,
            "max_total_tokens": 512,
            "max_binder_len": 512 - 178 - 146,
            "seed_token_budgets": {
                "T4C_A2_step26": 178 + 126 + 146,
                "T4D_A2_step20": 178 + 126 + 146,
                "T4E_T1_v2_rescued": 178 + 140 + 146,
                "T4F_T2_seed2_beta": 178 + 125 + 146,
            },
        },
        "files": {
            "fasta": str(fasta_path),
            "fasta_sha256": _sha256(fasta_path),
            "msa_json": str(msa_path),
            "msa_json_sha256": _sha256(msa_path),
            "wt_msa_json": str(wt_msa_json),
            "wt_msa_json_sha256": _sha256(wt_msa_json),
            "full_bare_cif": str(full_bare_cif) if full_bare_cif.exists() else None,
            "full_bare_cif_sha256": _sha256(full_bare_cif) if full_bare_cif.exists() else None,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Sushi 4-5 (549..726) 8x SER target FASTA + W10-05 masked MSA.")
    ap.add_argument("--wt-msa-json", type=Path, default=DEFAULT_WT_MSA_JSON)
    ap.add_argument("--wt-lectin-cif", type=Path, default=DEFAULT_WT_LECTIN_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    rep = generate_sushi4_5_8ser_target(
        wt_msa_json=args.wt_msa_json,
        wt_lectin_cif=args.wt_lectin_cif,
        full_bare_cif=args.full_bare_cif,
        out_dir=args.out_dir,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
