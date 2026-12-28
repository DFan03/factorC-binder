#!/usr/bin/env python3
"""Wave 12 W11-48 Template-Fixed Native 1AFB Calibration Builder (Colab L4 <= 512 tokens).

Fixes all 3 root causes of the prior template-free / single-seq `1AFB` calibration failure:
  1. Real `Sushi4-5` MSA (`549..726`, `178 aa`, local `N624=51` `NGT`, >= 2,000 homologs) cropped from
     `full_bare_data.json` / pre-cropped `sushi4_5_549_726_unpaired_msa.json`.
  2. Native `1AFB` single-chain mmCIF structure template (`resids 73..226`, `154 aa`, `release_date=1996-04-03`,
     with `cis-Pro186` intact) so `1AFB` folds `pLDDT >= 85` and preserves the `QPD` `cis-Pro` loop.
  3. 3-arm Ca2+ stoichiometry titration isolated in `<out_dir>/colab_l4/` (strictly 3 AF3 JSONs, ZERO non-AF3 files):
       - `2x CCD:CA` (`480` tokens): Site 1 structural + Site 2 sugar-binding Ca2+
       - `1x CCD:CA` (`479` tokens): Site 2 Ca2+ only
       - `0x CA`     (`478` tokens): EDTA negative control
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
for _p in (str(HALL_DIR), str(DESIGN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_wave10_batch1_fusion as b1  # noqa: E402
from af3_hall import predictor  # noqa: E402
from af3_hall.scoring import AA3_TO_1  # noqa: E402

DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders" / "results" / "wave12_1afb_template_cal"
DEFAULT_SUSHI45_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_unpaired_msa.json"
DEFAULT_1AFB_CIF = REPO_ROOT / "glyco_binders" / "references" / "ca2_motifs" / "1AFB.cif"

SUSHI45_START_1BASED = 549
SUSHI45_END_1BASED = 726
SUSHI45_LEN = SUSHI45_END_1BASED - SUSHI45_START_1BASED + 1  # 178 aa
SUSHI45_LOCAL_N624_1BASED = 51
NATIVE_1AFB_LEN = 154
CIS_PRO_0BASED = 113  # auth 186 in 1AFB (73 + 113 = 186)
COLAB_L4_MAX_TOKENS = 512

# Exact AF3 v3.0.1 token counts per CCD ligand (confirmed on Colab L4 AF3 confidences.json)
CCD_TOKEN_COUNTS: dict[str, int] = {
    "NAG": 14,
    "FUC": 10,
    "BMA": 11,
    "MAN": 11,
    "GAL": 11,
    "CA": 1,
}

CALIBRATION_ARMS: tuple[tuple[str, int, str], ...] = (
    ("wave12_1afb_tpl_s4s5_n624_2ca_s101", 2, "2x CCD:CA (Site 1 structural + Site 2 sugar-binding)"),
    ("wave12_1afb_tpl_s4s5_n624_1ca_s101", 1, "1x CCD:CA (Site 2 sugar-binding)"),
    ("wave12_1afb_tpl_s4s5_n624_0ca_edta_s101", 0, "0x CA (EDTA negative control)"),
)

_AA_CHEM_COMP_BLOCK = """loop_
_chem_comp.formula
_chem_comp.formula_weight
_chem_comp.id
_chem_comp.mon_nstd_flag
_chem_comp.name
_chem_comp.pdbx_synonyms
_chem_comp.type
"C3 H7 N O2"     89.093  ALA y ALANINE         ? "L-peptide linking"
"C6 H15 N4 O2 1" 175.209 ARG y ARGININE        ? "L-peptide linking"
"C4 H8 N2 O3"    132.118 ASN y ASPARAGINE      ? "L-peptide linking"
"C4 H7 N O4"     133.103 ASP y "ASPARTIC ACID" ? "L-peptide linking"
"C3 H7 N O2 S"   121.158 CYS y CYSTEINE        ? "L-peptide linking"
"C5 H10 N2 O3"   146.144 GLN y GLUTAMINE       ? "L-peptide linking"
"C5 H9 N O4"     147.129 GLU y "GLUTAMIC ACID" ? "L-peptide linking"
"C2 H5 N O2"     75.067  GLY y GLYCINE         ? "peptide linking"
"C6 H10 N3 O2 1" 156.162 HIS y HISTIDINE       ? "L-peptide linking"
"C6 H13 N O2"    131.173 ILE y ISOLEUCINE      ? "L-peptide linking"
"C6 H13 N O2"    131.173 LEU y LEUCINE         ? "L-peptide linking"
"C6 H15 N2 O2 1" 147.195 LYS y LYSINE          ? "L-peptide linking"
"C5 H11 N O2 S"  149.211 MET y METHIONINE      ? "L-peptide linking"
"C9 H11 N O2"    165.189 PHE y PHENYLALANINE   ? "L-peptide linking"
"C5 H9 N O2"     115.130 PRO y PROLINE         ? "L-peptide linking"
"C3 H7 N O3"     105.093 SER y SERINE          ? "L-peptide linking"
"C4 H9 N O3"     119.119 THR y THREONINE       ? "L-peptide linking"
"C11 H12 N2 O2"  204.225 TRP y TRYPTOPHAN      ? "L-peptide linking"
"C9 H11 N O3"    181.189 TYR y TYROSINE        ? "L-peptide linking"
"C5 H11 N O2"    117.146 VAL y VALINE          ? "L-peptide linking"
#
"""


def _calc_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(math.degrees(math.atan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def load_sushi45_seq_and_msa(
    *,
    sushi45_msa_json: Path = DEFAULT_SUSHI45_MSA_JSON,
    full_bare_json: Path | None = None,
    min_msa_seqs: int = 100,
) -> tuple[str, tuple[str, str, list[Any]], int]:
    """Load real Sushi4-5 (549..726, 178 aa) sequence & unpairedMsa, cropping from full_bare_data.json if given."""
    if full_bare_json is not None:
        if not full_bare_json.exists():
            raise FileNotFoundError(f"full_bare_json not found: {full_bare_json}")
        payload = json.loads(full_bare_json.read_text(encoding="utf-8"))
        prot = payload["sequences"][0]["protein"]
        full_seq = str(prot["sequence"]).strip().upper()
        if len(full_seq) < SUSHI45_END_1BASED:
            raise ValueError(f"Expected >= {SUSHI45_END_1BASED} aa in {full_bare_json}, got {len(full_seq)}")
        s45_seq = full_seq[SUSHI45_START_1BASED - 1 : SUSHI45_END_1BASED]
        unpaired, _paired, _tpl = predictor.extract_msa_fields(payload, s45_seq)
    else:
        if not sushi45_msa_json.exists():
            raise FileNotFoundError(f"Sushi4-5 MSA JSON not found: {sushi45_msa_json}")
        payload = json.loads(sushi45_msa_json.read_text(encoding="utf-8"))
        prot = payload["sequences"][0]["protein"] if "sequences" in payload else payload
        s45_seq = str(prot["sequence"]).strip().upper()
        unpaired, _paired, _tpl = predictor.extract_msa_fields(payload, s45_seq)

    if len(s45_seq) != SUSHI45_LEN:
        raise ValueError(f"Expected {SUSHI45_LEN}-aa Sushi4-5 sequence, got {len(s45_seq)}")
    if s45_seq[SUSHI45_LOCAL_N624_1BASED - 1 : SUSHI45_LOCAL_N624_1BASED + 2] != "NGT":
        raise ValueError(
            f"Expected NGT sequon at local pos {SUSHI45_LOCAL_N624_1BASED}, got "
            f"{s45_seq[SUSHI45_LOCAL_N624_1BASED - 1 : SUSHI45_LOCAL_N624_1BASED + 2]!r}"
        )
    recs = predictor.parse_a3m(unpaired)
    if not recs or recs[0][1].upper() != s45_seq:
        raise ValueError("Sushi4-5 unpairedMsa query row does not match Sushi4-5 sequence")
    if len(recs) < int(min_msa_seqs):
        raise ValueError(
            f"Sushi4-5 unpairedMsa has only {len(recs)} sequences (< {min_msa_seqs}); refusing single-seq fallback"
        )
    return s45_seq, (unpaired, "", []), len(recs)


def build_1afb_single_chain_template(cif_1afb: Path = DEFAULT_1AFB_CIF) -> tuple[str, dict[str, Any], float]:
    """Extract clean single-chain mmCIF template from native 1AFB.cif for official AF3 v3.0.1."""
    if not cif_1afb.exists():
        raise FileNotFoundError(f"1AFB.cif not found: {cif_1afb}")
    lines = cif_1afb.read_text(encoding="utf-8").splitlines()
    atom_cols = [ln.strip() for ln in lines if ln.strip().startswith("_atom_site.")]
    if not atom_cols:
        raise ValueError(f"Missing _atom_site columns in {cif_1afb}")

    col_idx = {name: idx for idx, name in enumerate(atom_cols)}
    required = (
        "_atom_site.group_PDB",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.pdbx_PDB_model_num",
    )
    for req in required:
        if req not in col_idx:
            raise ValueError(f"Missing required column {req} in {cif_1afb}")

    res_comp: dict[int, str] = {}
    res_atoms: dict[int, dict[str, np.ndarray]] = {}
    atom_rows: list[str] = []
    atom_id = 1
    for ln in lines:
        if not ln.startswith("ATOM "):
            continue
        toks = ln.split()
        if len(toks) < len(atom_cols):
            continue
        if (
            toks[col_idx["_atom_site.label_asym_id"]] != "A"
            or toks[col_idx["_atom_site.label_entity_id"]] != "1"
            or toks[col_idx["_atom_site.pdbx_PDB_model_num"]] != "1"
        ):
            continue
        alt = toks[col_idx["_atom_site.label_alt_id"]]
        if alt not in (".", "A"):
            continue
        lseq = int(toks[col_idx["_atom_site.label_seq_id"]])
        comp = toks[col_idx["_atom_site.label_comp_id"]].upper()
        aname = toks[col_idx["_atom_site.label_atom_id"]]
        el = toks[col_idx["_atom_site.type_symbol"]].upper()
        x = float(toks[col_idx["_atom_site.Cartn_x"]])
        y = float(toks[col_idx["_atom_site.Cartn_y"]])
        z = float(toks[col_idx["_atom_site.Cartn_z"]])
        occ = float(toks[col_idx["_atom_site.occupancy"]])
        bfac = float(toks[col_idx["_atom_site.B_iso_or_equiv"]])

        res_comp[lseq] = comp
        res_atoms.setdefault(lseq, {})[aname] = np.array([x, y, z], dtype=np.float64)
        atom_rows.append(
            f"ATOM {atom_id:<5d} {el:<2s} {aname:<4s} . {comp:<3s} A 1 {lseq:<4d} ? "
            f"{x:8.3f} {y:8.3f} {z:8.3f} {occ:5.2f} {bfac:6.2f} ? {lseq:<4d} {comp:<3s} A {aname:<4s} 1"
        )
        atom_id += 1

    seq_ids = sorted(res_comp)
    if seq_ids != list(range(1, NATIVE_1AFB_LEN + 1)):
        raise ValueError(f"Expected contiguous 1..{NATIVE_1AFB_LEN} residues in 1AFB chain A, got {len(seq_ids)}")
    seq_1afb = "".join(AA3_TO_1[res_comp[i]] for i in seq_ids)

    # Verify native cis-Pro186 (1-based label_seq_id 114, 0-based 113)
    p_idx = CIS_PRO_0BASED + 1
    if res_comp[p_idx] != "PRO":
        raise ValueError(f"Expected PRO at 1AFB label_seq_id {p_idx}, got {res_comp[p_idx]}")
    cis_omega = _calc_dihedral_deg(
        res_atoms[p_idx - 1]["CA"],
        res_atoms[p_idx - 1]["C"],
        res_atoms[p_idx]["N"],
        res_atoms[p_idx]["CA"],
    )
    if abs(cis_omega) >= 30.0:
        raise ValueError(f"Expected cis-Pro186 (|omega| < 30 deg) in 1AFB template, got {cis_omega:.2f}")

    poly_seq_rows = [f"1 n {res_comp[i]} {i}" for i in seq_ids]
    poly_scheme_rows = [f"A {i} 1 n {res_comp[i]} . {i} A {i}" for i in seq_ids]
    mmcif_parts = [
        "data_1AFB",
        "#",
        "_entry.id 1AFB",
        "#",
        "_exptl.entry_id 1AFB",
        "_exptl.method 'X-RAY DIFFRACTION'",
        "#",
        "loop_",
        "_pdbx_audit_revision_history.ordinal",
        "_pdbx_audit_revision_history.data_content_type",
        "_pdbx_audit_revision_history.major_revision",
        "_pdbx_audit_revision_history.minor_revision",
        "_pdbx_audit_revision_history.revision_date",
        "1 'Structure model' 1 0 1996-04-03",
        "#",
        _AA_CHEM_COMP_BLOCK.rstrip(),
        "_entity.id 1",
        "_entity.type polymer",
        "_entity.src_method man",
        "_entity.pdbx_description 'MANNOSE-BINDING PROTEIN-A'",
        "_entity.pdbx_number_of_molecules 1",
        "#",
        "_entity_poly.entity_id 1",
        "_entity_poly.type 'polypeptide(L)'",
        "_entity_poly.nstd_linkage no",
        "_entity_poly.nstd_monomer no",
        "_entity_poly.pdbx_strand_id A",
        "#",
        "loop_",
        "_entity_poly_seq.entity_id",
        "_entity_poly_seq.hetero",
        "_entity_poly_seq.mon_id",
        "_entity_poly_seq.num",
        *poly_seq_rows,
        "#",
        "loop_",
        "_pdbx_poly_seq_scheme.asym_id",
        "_pdbx_poly_seq_scheme.auth_seq_num",
        "_pdbx_poly_seq_scheme.entity_id",
        "_pdbx_poly_seq_scheme.hetero",
        "_pdbx_poly_seq_scheme.mon_id",
        "_pdbx_poly_seq_scheme.pdb_ins_code",
        "_pdbx_poly_seq_scheme.pdb_seq_num",
        "_pdbx_poly_seq_scheme.pdb_strand_id",
        "_pdbx_poly_seq_scheme.seq_id",
        *poly_scheme_rows,
        "#",
        "loop_",
        "_struct_asym.id",
        "_struct_asym.pdbx_blank_PDB_chainid_flag",
        "_struct_asym.pdbx_modified",
        "_struct_asym.entity_id",
        "_struct_asym.details",
        "A N N 1 ?",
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
        "_atom_site.pdbx_formal_charge",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
        *atom_rows,
        "#",
    ]
    mmcif_str = "\n".join(mmcif_parts) + "\n"
    indices = list(range(NATIVE_1AFB_LEN))
    template_dict = {
        "mmcif": mmcif_str,
        "queryIndices": indices,
        "templateIndices": indices,
    }
    return seq_1afb, template_dict, round(cis_omega, 3)


def estimate_af3_tokens(payload: Mapping[str, Any]) -> int:
    """Compute exact AF3 token count (1/aa for protein + per-CCD token count for glycan/CA ligands)."""
    total = 0
    for entry in payload.get("sequences", []):
        if "protein" in entry:
            total += len(str(entry["protein"]["sequence"]))
        elif "ligand" in entry:
            for ccd in entry["ligand"].get("ccdCodes", []):
                if ccd not in CCD_TOKEN_COUNTS:
                    raise KeyError(f"Unknown CCD code for token counting: {ccd!r}")
                total += CCD_TOKEN_COUNTS[ccd]
    return total


def build_1afb_template_cal_json(
    *,
    name: str,
    s45_seq: str,
    s45_msa_fields: tuple[str, str, list[Any]],
    seq_1afb: str,
    template_1afb: Mapping[str, Any],
    ca_count: int,
    seed: int = 101,
) -> dict[str, Any]:
    """Build single <= 512-token AF3 input JSON with real Sushi4-5 MSA, native 1AFB template, and {0,1,2} CA."""
    if ca_count not in (0, 1, 2):
        raise ValueError(f"ca_count must be 0, 1, or 2, got {ca_count}")
    pl = b1.build_batch1_af3_json(
        name=name,
        target_seq=s45_seq,
        target_msa_fields=s45_msa_fields,
        binder_seq=seq_1afb,
        binder_msa_fields=(f">B\n{seq_1afb}\n", "", [dict(template_1afb)]),
        glycan_anchors_1based=(SUSHI45_LOCAL_N624_1BASED,),
        seed=int(seed),
    )
    for ca_idx in range(ca_count):
        chain_id = chr(ord("O") + ca_idx)
        pl["sequences"].append({"ligand": {"id": chain_id, "ccdCodes": ["CA"]}})
    n_tok = estimate_af3_tokens(pl)
    if n_tok > COLAB_L4_MAX_TOKENS:
        raise ValueError(f"{name} exceeds Colab L4 {COLAB_L4_MAX_TOKENS}-token cap: {n_tok}")
    return pl


def prep_wave12_1afb_template_cal(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    sushi45_msa_json: Path = DEFAULT_SUSHI45_MSA_JSON,
    full_bare_json: Path | None = None,
    cif_1afb: Path = DEFAULT_1AFB_CIF,
    seed: int = 101,
) -> dict[str, Any]:
    """Emit strictly 3 <=512-token AF3 JSONs into <out_dir>/colab_l4/ (ZERO non-AF3 files inside colab_l4/)."""
    s45_seq, s45_msa, n_s45_msa = load_sushi45_seq_and_msa(
        sushi45_msa_json=sushi45_msa_json,
        full_bare_json=full_bare_json,
    )
    seq_1afb, tpl_1afb, cis_omega = build_1afb_single_chain_template(cif_1afb=cif_1afb)

    out_dir.mkdir(parents=True, exist_ok=True)
    colab_l4_dir = out_dir / "colab_l4"
    colab_l4_dir.mkdir(parents=True, exist_ok=True)
    # Enforce strict isolation: remove any pre-existing non-target files in colab_l4/
    for stale in colab_l4_dir.iterdir():
        if stale.is_file() or stale.is_symlink():
            stale.unlink()

    arms_meta: list[dict[str, Any]] = []
    for arm_name, ca_count, desc in CALIBRATION_ARMS:
        pl = build_1afb_template_cal_json(
            name=arm_name,
            s45_seq=s45_seq,
            s45_msa_fields=s45_msa,
            seq_1afb=seq_1afb,
            template_1afb=tpl_1afb,
            ca_count=ca_count,
            seed=seed,
        )
        jp = colab_l4_dir / f"{arm_name}.json"
        jp.write_text(json.dumps(pl, indent=2) + "\n", encoding="utf-8")
        arms_meta.append(
            {
                "name": arm_name,
                "description": desc,
                "ca_count": ca_count,
                "tokens": estimate_af3_tokens(pl),
                "json_path": str(jp),
            }
        )

    dir_files = sorted(p.name for p in colab_l4_dir.iterdir())
    if len(dir_files) != 3 or not all(fn.endswith(".json") for fn in dir_files):
        raise RuntimeError(f"Isolation violation in {colab_l4_dir}: {dir_files}")

    manifest = {
        "status": "WAVE12_1AFB_TEMPLATE_CAL_READY",
        "colab_l4_dir": str(colab_l4_dir),
        "colab_l4_files": dir_files,
        "sushi45_len": len(s45_seq),
        "sushi45_msa_seqs": n_s45_msa,
        "native_1afb_len": len(seq_1afb),
        "native_1afb_cis_pro186_omega_deg": cis_omega,
        "arms": arms_meta,
    }
    (out_dir / "prep_wave12_1afb_template_cal_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Build template-fixed 1AFB calibration AF3 JSONs for Colab L4.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--sushi45-msa-json", type=Path, default=DEFAULT_SUSHI45_MSA_JSON)
    ap.add_argument("--full-bare-json", type=Path, default=None)
    ap.add_argument("--cif-1afb", type=Path, default=DEFAULT_1AFB_CIF)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()
    manifest = prep_wave12_1afb_template_cal(
        out_dir=args.out_dir,
        sushi45_msa_json=args.sushi45_msa_json,
        full_bare_json=args.full_bare_json,
        cif_1afb=args.cif_1afb,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
