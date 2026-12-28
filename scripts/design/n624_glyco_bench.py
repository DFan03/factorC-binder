#!/usr/bin/env python3
"""Stage-2 Glyco-Epitope Benchmark Pipeline & Scorers (N624-G01).

Pure input builders, sequence-hygiene guards, covalent glycan stereochemistry
validators, glycan-binder interface/ipSAE scorers, and unbiased Oracle 1-5
gate evaluators for N624 N-glycan targeting.

All geometry/interface functions support Biotite AtomArray + NumPy when installed
as well as lightweight duck-typed synthetic atom records for stdlib unit tests.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import difflib
import json
import logging
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

LOG = logging.getLogger("n624_glyco_bench")

CANONICAL_AAS: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")
SEQUON_LOOKAHEAD_RE = re.compile(r"(?=N[^P][ST])")
VALID_TRACKS: frozenset[str] = frozenset({"ligandmpnn", "boltzif", "rfd4_raw"})

# Human Ubiquitin (76 aa) — hard guard against trivial Ubiquitin-fold mimics.
HUMAN_UBIQUITIN_SEQ: str = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)
FORBIDDEN_LEN_MIN: int = 73
FORBIDDEN_LEN_MAX: int = 76
MAX_UBIQUITIN_SEQ_ID: float = 0.70

SUGAR_CCDS: frozenset[str] = frozenset({"NAG", "BMA", "MAN", "FUC", "GAL"})
PYRANOSE_RING_ATOMS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "O5")
GLYCOSIDIC_ACCEPTOR_ATOMS: frozenset[str] = frozenset({"O2", "O3", "O4", "O6"})
AROMATIC_RING_ATOMS: dict[str, tuple[str, ...]] = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
}
VDW_RADII: dict[str, float] = {
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "S": 1.80,
    "P": 1.80,
}

LINEAGE_COLS: list[str] = [
    "campaign_id",
    "cycle",
    "arm",
    "target_glycoform",
    "source_backbone",
    "sequence_track",
    "design_id",
    "binder_len",
    "sequence",
    "cys_cnt",
    "pro_cnt",
    "sequon_cnt",
    "n_predicted_structures",
]

SCORE_COLS: list[str] = LINEAGE_COLS + [
    "glyco_stereo_ok",
    "glyco_ipTM",
    "glyco_binder_vs_target_iptm",
    "glyco_binder_vs_glycan_iptm",
    "glyco_binder_vs_glycan_iptm_mean",
    "glyco_ipSAE_total",
    "glyco_ipSAE_glycan",
    "glyco_core_rmsd",
    "glycan_contacts_45",
    "n_sugars_contacted",
    "glycan_hbonds_35",
    "ch_pi_contacts",
    "unsat_buried_stem_polars",
    "glycan_delta_rasa",
    "sushi4_rim_residues",
    "sushi4_rim_atoms",
    "sushi4_rim_contacts",
    "bare_ipTM",
    "bare_ipSAE",
    "bare_nc45",
    "delta_ipTM",
    "delta_ipSAE",
    "cross_glyco_ipTM",
    "cross_core_rmsd",
    "cross_delta_ipTM",
    "mono_plddt",
    "mono_rmsd",
    "intact_clash_ok",
    "arm2_glyco_ipTM",
    "arm2_glycan_contacts",
    "oracle1_pass",
    "oracle2_pass",
    "oracle3_pass",
    "oracle5_pass",
    "all_oracles_pass",
]


@dataclasses.dataclass(frozen=True)
class SugarNode:
    """Single monosaccharide residue in a covalent N-glycan tree."""

    node_id: str
    ccd: str
    parent_id: str
    parent_atom: str
    child_atom: str = "C1"


_A1G0F_NODES: tuple[SugarNode, ...] = (
    SugarNode("R1", "NAG", "ASN", "ND2", "C1"),
    SugarNode("R2", "NAG", "R1", "O4", "C1"),
    SugarNode("R_FUC", "FUC", "R1", "O6", "C1"),
    SugarNode("R3", "BMA", "R2", "O4", "C1"),
    SugarNode("R4", "MAN", "R3", "O3", "C1"),
    SugarNode("R5", "MAN", "R3", "O6", "C1"),
    SugarNode("R6", "NAG", "R4", "O2", "C1"),
)

_A3G0F_NODES: tuple[SugarNode, ...] = _A1G0F_NODES + (
    SugarNode("R7", "NAG", "R4", "O4", "C1"),
    SugarNode("R8", "NAG", "R5", "O2", "C1"),
)

_A3G0_NODES: tuple[SugarNode, ...] = tuple(n for n in _A3G0F_NODES if n.node_id != "R_FUC")

_A3G3F_NODES: tuple[SugarNode, ...] = _A3G0F_NODES + (
    SugarNode("R10", "GAL", "R6", "O4", "C1"),
    SugarNode("R11", "GAL", "R7", "O4", "C1"),
    SugarNode("R12", "GAL", "R8", "O4", "C1"),
)

_A4G2F_NODES: tuple[SugarNode, ...] = _A3G0F_NODES + (
    SugarNode("R9", "NAG", "R5", "O6", "C1"),
    SugarNode("R10", "GAL", "R6", "O4", "C1"),
    SugarNode("R11", "GAL", "R8", "O4", "C1"),
)

GLYCOFORM_TREES: dict[str, tuple[SugarNode, ...]] = {
    "A1G0F": _A1G0F_NODES,
    "A3G0": _A3G0_NODES,
    "A3G0F": _A3G0F_NODES,
    "A3G3F": _A3G3F_NODES,
    "A4G2F": _A4G2F_NODES,
}


# ---------------- IO & determinism helpers ----------------
def seed_everything(seed: int = 1) -> None:
    """Seed Python stdlib RNG and NumPy (when available) deterministically."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def read_tsv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 TSV file into a list of row dicts."""
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return []
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    cols: Sequence[str] | None = None,
) -> None:
    """Write rows to a UTF-8 TSV file without mutating input dicts."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(cols) if cols is not None else list(dict.fromkeys(k for r in rows for k in r))
    if not fieldnames:
        p.write_text("", encoding="utf-8")
        return

    def _fmt(val: object) -> str:
        if val is None:
            return ""
        if isinstance(val, float):
            if math.isnan(val) or math.isinf(val):
                return ""
            return f"{val:.4f}"
        return str(val)

    with p.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k, "")) for k in fieldnames})


def _dump_yaml(data: object) -> str:
    """Serialize nested dict/list structures to clean YAML (uses PyYAML if present)."""
    try:
        import yaml

        return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)
    except ImportError:
        pass

    def _scalar(val: object) -> str:
        if val is None:
            return "null"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, (int, float)):
            return str(val)
        s = str(val)
        if s == "" or any(c in s for c in ":#{}[],&*!|>'\"%@`\n") or s.strip() != s:
            return json.dumps(s)
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return json.dumps(s)
        return s

    def _is_flat_list(seq: list[object]) -> bool:
        return all(not isinstance(x, (dict, list)) for x in seq)

    def _emit(obj: object, indent: int) -> list[str]:
        pad = " " * indent
        lines: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict) and v:
                    lines.append(f"{pad}{k}:")
                    lines.extend(_emit(v, indent + 2))
                elif isinstance(v, list):
                    if not v:
                        lines.append(f"{pad}{k}: []")
                    elif _is_flat_list(v) and len(v) <= 6:
                        lines.append(f"{pad}{k}: [{', '.join(_scalar(x) for x in v)}]")
                    else:
                        lines.append(f"{pad}{k}:")
                        lines.extend(_emit(v, indent + 2))
                else:
                    lines.append(f"{pad}{k}: {_scalar(v)}")
        elif isinstance(obj, list):
            for item in obj:
                if isinstance(item, dict) and item:
                    items = list(item.items())
                    k0, v0 = items[0]
                    if isinstance(v0, dict) and v0:
                        lines.append(f"{pad}- {k0}:")
                        lines.extend(_emit(v0, indent + 4))
                    elif isinstance(v0, list):
                        if not v0:
                            lines.append(f"{pad}- {k0}: []")
                        elif _is_flat_list(v0) and len(v0) <= 6:
                            lines.append(f"{pad}- {k0}: [{', '.join(_scalar(x) for x in v0)}]")
                        else:
                            lines.append(f"{pad}- {k0}:")
                            lines.extend(_emit(v0, indent + 4))
                    else:
                        lines.append(f"{pad}- {k0}: {_scalar(v0)}")
                    for k_rest, v_rest in items[1:]:
                        lines.extend(_emit({k_rest: v_rest}, indent + 2))
                else:
                    lines.append(f"{pad}- {_scalar(item)}")
        return lines

    return "\n".join(_emit(data, 0)) + "\n"


def _validate_target_asn(target_seq: str, target_n624_1based: int) -> str:
    seq = target_seq.strip().upper()
    if not seq:
        raise ValueError("target_seq must not be empty")
    if not (1 <= target_n624_1based <= len(seq)):
        raise ValueError(
            f"target_n624_1based={target_n624_1based} out of range 1..{len(seq)}"
        )
    if seq[target_n624_1based - 1] != "N":
        raise ValueError(
            f"target_seq[{target_n624_1based}]={seq[target_n624_1based - 1]!r}, expected 'N'"
        )
    return seq


def _chain_ids_for_tree(nodes: Sequence[SugarNode]) -> dict[str, str]:
    """Map sugar node_id -> single-letter chain ID starting at 'C'."""
    if len(nodes) > 24:
        raise ValueError("Glycan tree exceeds 24 chains (C..Z)")
    return {node.node_id: chr(ord("C") + idx) for idx, node in enumerate(nodes)}


def _tree_bond_tuples(
    nodes: Sequence[SugarNode],
    target_n624_1based: int,
) -> list[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    """Return covalent bond pairs ([parent_chain, res_1based, atom], [child_chain, 1, atom])."""
    chain_map = _chain_ids_for_tree(nodes)
    bonds: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    for node in nodes:
        child_chain = chain_map[node.node_id]
        if node.parent_id == "ASN":
            p_ref = ("A", int(target_n624_1based), node.parent_atom)
        else:
            p_ref = (chain_map[node.parent_id], 1, node.parent_atom)
        bonds.append((p_ref, (child_chain, 1, node.child_atom)))
    return bonds


def parse_a3m(text: str) -> list[tuple[str, str]]:
    """Parse A3M text into [(header, sequence_row), ...]."""
    recs: list[tuple[str, str]] = []
    head: str | None = None
    buf: list[str] = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if head is not None:
                recs.append((head, "".join(buf)))
            head, buf = ln, []
        else:
            buf.append(ln)
    if head is not None:
        recs.append((head, "".join(buf)))
    return recs


def crop_a3m_row(row: str, start: int, end: int) -> str:
    """Crop one A3M row to query columns [start, end) (0-based); keep insertions inside window."""
    out: list[str] = []
    col = 0
    for ch in row:
        if ch.islower():
            if start < col < end:
                out.append(ch)
            continue
        if start <= col < end:
            out.append(ch)
        col += 1
    return "".join(out)


def crop_a3m(text: str, start: int, end: int) -> str:
    """Crop A3M text to query columns [start, end); drop hits with no aligned residues in window."""
    recs = parse_a3m(text)
    if not recs:
        return ""
    kept: list[str] = []
    for idx, (hdr, row) in enumerate(recs):
        cropped = crop_a3m_row(row, start, end)
        if idx == 0 or cropped.replace("-", "").upper():
            kept.append(f"{hdr}\n{cropped}")
    return "\n".join(kept) + "\n"


_MSA_JSON_CACHE: dict[str, dict[str, Any]] = {}
_MSA_CROPPED_CACHE: dict[tuple[str, str], tuple[str, str, list[Any]]] = {}


def _extract_msa_fields(
    target_msa_json: Mapping[str, Any] | str | Path | None,
    target_seq: str,
) -> tuple[str, str, list[Any]]:
    """Resolve (unpairedMsa, pairedMsa, templates) from cached AF3 JSON, cropping substrings cleanly."""
    if target_msa_json is None:
        return f">target\n{target_seq}\n", "", []
    cache_path: str | None = None
    if isinstance(target_msa_json, (str, Path)):
        p = Path(target_msa_json).resolve()
        cache_path = str(p)
        cached_res = _MSA_CROPPED_CACHE.get((cache_path, target_seq))
        if cached_res is not None:
            return cached_res[0], cached_res[1], list(cached_res[2])
        payload = _MSA_JSON_CACHE.get(cache_path)
        if payload is None:
            payload = json.loads(p.read_text(encoding="utf-8"))
            _MSA_JSON_CACHE[cache_path] = payload
    else:
        payload = dict(target_msa_json)

    prot: Mapping[str, Any] = payload
    if "sequences" in payload:
        for entry in payload["sequences"]:
            if isinstance(entry, Mapping) and "protein" in entry:
                prot = entry["protein"]
                break

    raw_unpaired = str(prot.get("unpairedMsa") or "")
    raw_paired = str(prot.get("pairedMsa") or "")
    raw_templates = list(prot.get("templates") or [])
    cached_seq = str(prot.get("sequence") or "").strip().upper()
    if not cached_seq and raw_unpaired:
        recs = parse_a3m(raw_unpaired)
        if recs:
            cached_seq = "".join(ch for ch in recs[0][1] if not ch.islower()).upper()

    if not cached_seq or cached_seq == target_seq:
        res = (
            raw_unpaired or f">target\n{target_seq}\n",
            raw_paired,
            raw_templates,
        )
        if cache_path is not None:
            _MSA_CROPPED_CACHE[(cache_path, target_seq)] = (res[0], res[1], list(res[2]))
        return res

    if target_seq in cached_seq:
        start = cached_seq.index(target_seq)
        end = start + len(target_seq)
        unpaired = crop_a3m(raw_unpaired, start, end) if raw_unpaired else f">target\n{target_seq}\n"
        if raw_unpaired:
            q_recs = parse_a3m(unpaired)
            if not q_recs or q_recs[0][1].upper() != target_seq:
                raise ValueError("Cropped unpairedMsa query row does not match target_seq")
        paired = crop_a3m(raw_paired, start, end) if raw_paired else ""
        res = (unpaired, paired, [])
        if cache_path is not None:
            _MSA_CROPPED_CACHE[(cache_path, target_seq)] = (res[0], res[1], [])
        return res

    raise ValueError(
        f"target_seq (len={len(target_seq)}) is neither exact match nor substring of "
        f"cached MSA sequence (len={len(cached_seq)})"
    )


def extract_target_a3m(
    target_msa_json: Mapping[str, Any] | str | Path | None,
    target_seq: str,
) -> str:
    """Extract cropped unpaired A3M MSA text for `target_seq` (reusable by Boltz-2 Chain A)."""
    unpaired, _, _ = _extract_msa_fields(target_msa_json, target_seq.strip().upper())
    return unpaired


# ---------------- 2. Pure Input Builders ----------------
def build_af3_glyco_json(
    name: str,
    target_seq: str,
    target_n624_1based: int,
    glycoform: str | None,
    binder_seq: str | None = None,
    target_msa_json: Mapping[str, Any] | str | Path | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build an AlphaFold 3 JSON dict (dialect='alphafold3', version=1) for glycosylated or bare target."""
    t_seq = _validate_target_asn(target_seq, target_n624_1based)
    unpaired_msa, paired_msa, templates = _extract_msa_fields(target_msa_json, t_seq)

    sequences: list[dict[str, Any]] = [
        {
            "protein": {
                "id": "A",
                "sequence": t_seq,
                "unpairedMsa": unpaired_msa,
                "pairedMsa": paired_msa,
                "templates": templates,
            }
        }
    ]
    if binder_seq is not None:
        b_seq = binder_seq.strip().upper()
        if not b_seq:
            raise ValueError("binder_seq must not be empty when provided")
        sequences.append(
            {
                "protein": {
                    "id": "B",
                    "sequence": b_seq,
                    "unpairedMsa": f">b\n{b_seq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        )

    out: dict[str, Any] = {
        "name": str(name),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
    }
    if glycoform is None:
        return out

    if glycoform not in GLYCOFORM_TREES:
        raise ValueError(f"Unknown glycoform {glycoform!r}; expected one of {sorted(GLYCOFORM_TREES)}")
    nodes = GLYCOFORM_TREES[glycoform]
    chain_map = _chain_ids_for_tree(nodes)
    for node in nodes:
        sequences.append({"ligand": {"id": chain_map[node.node_id], "ccdCodes": [node.ccd]}})

    out["bondedAtomPairs"] = [
        [[p[0], p[1], p[2]], [c[0], c[1], c[2]]]
        for p, c in _tree_bond_tuples(nodes, target_n624_1based)
    ]
    return out


def build_boltz2_glyco_dict(
    target_seq: str,
    target_n624_1based: int,
    glycoform: str | None,
    binder_seq: str | None = None,
    msa_path: str | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a Boltz-2 YAML specification dictionary with offline msa='empty' default."""
    t_seq = _validate_target_asn(target_seq, target_n624_1based)
    if isinstance(msa_path, Mapping):
        msa_a = str(msa_path.get("A") or "empty")
        msa_b = str(msa_path.get("B") or "empty")
    elif msa_path:
        msa_a = str(msa_path)
        msa_b = "empty"
    else:
        msa_a = "empty"
        msa_b = "empty"

    sequences: list[dict[str, Any]] = [
        {"protein": {"id": "A", "sequence": t_seq, "msa": msa_a}}
    ]
    if binder_seq is not None:
        b_seq = binder_seq.strip().upper()
        if not b_seq:
            raise ValueError("binder_seq must not be empty when provided")
        sequences.append({"protein": {"id": "B", "sequence": b_seq, "msa": msa_b}})

    spec: dict[str, Any] = {"version": 1, "sequences": sequences}
    if glycoform is None:
        return spec

    if glycoform not in GLYCOFORM_TREES:
        raise ValueError(f"Unknown glycoform {glycoform!r}; expected one of {sorted(GLYCOFORM_TREES)}")
    nodes = GLYCOFORM_TREES[glycoform]
    chain_map = _chain_ids_for_tree(nodes)
    for node in nodes:
        sequences.append({"ligand": {"id": chain_map[node.node_id], "ccd": node.ccd}})
    spec["constraints"] = [
        {"bond": {"atom1": [p[0], p[1], p[2]], "atom2": [c[0], c[1], c[2]]}}
        for p, c in _tree_bond_tuples(nodes, target_n624_1based)
    ]
    return spec


def build_boltz2_glyco_yaml(
    target_seq: str,
    target_n624_1based: int,
    glycoform: str | None,
    binder_seq: str | None = None,
    *,
    msa_path: str | Mapping[str, str] | None = None,
    as_dict: bool = False,
) -> str | dict[str, Any]:
    """Build Boltz-2 YAML string (or dict when as_dict=True) for glycosylated or bare target."""
    spec = build_boltz2_glyco_dict(
        target_seq,
        target_n624_1based,
        glycoform,
        binder_seq=binder_seq,
        msa_path=msa_path,
    )
    return spec if as_dict else _dump_yaml(spec)


def _format_res_sel(res: Sequence[int] | str | None) -> str | None:
    if res is None:
        return None
    if isinstance(res, str):
        return res.strip() or None
    vals = sorted({int(x) for x in res})
    return ",".join(str(x) for x in vals) if vals else None


def build_boltzgen_glyco_dict(
    target_cif_or_seq: str | Path,
    target_n624_1based: int,
    glycoform: str | None,
    binder_min_len: int,
    binder_max_len: int,
    binding_res: Sequence[int] | str | None,
    not_binding_res: Sequence[int] | str | None,
) -> dict[str, Any]:
    """Build BoltzGen YAML spec dict enforcing the 73-76 aa Ubiquitin-length hard ban."""
    if binder_min_len < 1 or binder_max_len < binder_min_len:
        raise ValueError(f"Invalid binder length range {binder_min_len}..{binder_max_len}")
    if not (binder_max_len < FORBIDDEN_LEN_MIN or binder_min_len > FORBIDDEN_LEN_MAX):
        raise ValueError(
            f"Binder length range {binder_min_len}..{binder_max_len} overlaps forbidden "
            f"{FORBIDDEN_LEN_MIN}-{FORBIDDEN_LEN_MAX} aa window"
        )

    entities: list[dict[str, Any]] = [
        {"protein": {"id": "B", "sequence": f"{int(binder_min_len)}..{int(binder_max_len)}"}}
    ]
    b_str = _format_res_sel(binding_res)
    nb_str = _format_res_sel(not_binding_res)
    bt_entry: dict[str, Any] = {"id": "A"}
    if b_str is not None:
        bt_entry["binding"] = b_str
    if nb_str is not None:
        bt_entry["not_binding"] = nb_str

    raw_target = str(target_cif_or_seq)
    is_struct_file = isinstance(target_cif_or_seq, Path) or raw_target.lower().endswith(
        (".cif", ".pdb")
    )

    spec: dict[str, Any] = {"entities": entities}
    if is_struct_file:
        include_list: list[dict[str, Any]] = [{"chain": {"id": "A"}}]
        binding_list: list[dict[str, Any]] = []
        if b_str is not None or nb_str is not None:
            binding_list.append({"chain": bt_entry})
        if glycoform is not None:
            if glycoform not in GLYCOFORM_TREES:
                raise ValueError(
                    f"Unknown glycoform {glycoform!r}; expected one of {sorted(GLYCOFORM_TREES)}"
                )
            nodes = GLYCOFORM_TREES[glycoform]
            chain_map = _chain_ids_for_tree(nodes)
            stem_node_ids = {"R1", "R2", "R_FUC", "R3"}
            for node in nodes:
                ch = chain_map[node.node_id]
                include_list.append({"chain": {"id": ch}})
                if node.node_id in stem_node_ids:
                    # Strictly mark ONLY conserved stem sugars as binding; never set not_binding on ligands.
                    binding_list.append({"chain": {"id": ch, "binding": "all"}})
        file_block: dict[str, Any] = {
            "path": raw_target,
            "include": include_list,
        }
        if binding_list:
            file_block["binding_types"] = binding_list
        entities.append({"file": file_block})
        return spec

    t_seq = _validate_target_asn(raw_target, target_n624_1based)
    prot_block: dict[str, Any] = {"id": "A", "sequence": t_seq}
    if b_str is not None or nb_str is not None:
        prot_block["binding_types"] = [{"chain": bt_entry}]
    entities.append({"protein": prot_block})

    if glycoform is not None:
        if glycoform not in GLYCOFORM_TREES:
            raise ValueError(
                f"Unknown glycoform {glycoform!r}; expected one of {sorted(GLYCOFORM_TREES)}"
            )
        nodes = GLYCOFORM_TREES[glycoform]
        chain_map = _chain_ids_for_tree(nodes)
        for node in nodes:
            entities.append({"ligand": {"id": chain_map[node.node_id], "ccd": node.ccd}})
        spec["constraints"] = [
            {"bond": {"atom1": [p[0], p[1], p[2]], "atom2": [c[0], c[1], c[2]]}}
            for p, c in _tree_bond_tuples(nodes, target_n624_1based)
        ]
        spec["leaving_atoms"] = [
            {"atom": [chain_map[node.node_id], 1, "O1"]} for node in nodes
        ]
    return spec


def build_boltzgen_glyco_yaml(
    target_cif_or_seq: str | Path,
    target_n624_1based: int,
    glycoform: str | None,
    binder_min_len: int,
    binder_max_len: int,
    binding_res: Sequence[int] | str | None,
    not_binding_res: Sequence[int] | str | None,
    *,
    as_dict: bool = False,
) -> str | dict[str, Any]:
    """Build BoltzGen YAML string (or dict when as_dict=True) enforcing the 73-76 aa ban."""
    spec = build_boltzgen_glyco_dict(
        target_cif_or_seq,
        target_n624_1based,
        glycoform,
        binder_min_len,
        binder_max_len,
        binding_res,
        not_binding_res,
    )
    return spec if as_dict else _dump_yaml(spec)


def format_chai1_glycan_tree(glycoform: str) -> str:
    """Format a GLYCOFORM_TREES entry into Chai-1 linkage notation matching glycan_lib.chai_string."""
    if glycoform not in GLYCOFORM_TREES:
        raise ValueError(f"Unknown glycoform {glycoform!r}; expected one of {sorted(GLYCOFORM_TREES)}")
    nodes = GLYCOFORM_TREES[glycoform]
    by_id = {n.node_id: n for n in nodes}
    children: dict[str, list[SugarNode]] = {n.node_id: [] for n in nodes}
    root: SugarNode | None = None
    for node in nodes:
        if node.parent_id == "ASN":
            root = node
        else:
            children[node.parent_id].append(node)
    if root is None:
        raise ValueError(f"Glycoform {glycoform!r} has no ASN-linked root")

    # Sort FUC before non-FUC branches at reducing core, then ascending parent link atom index.
    def _render(node_id: str) -> str:
        node = by_id[node_id]
        kids = sorted(
            children[node_id],
            key=lambda k: (0 if k.ccd == "FUC" else 1, int(k.parent_atom[1:]), k.node_id),
        )
        if not kids:
            return node.ccd
        sub = "".join(
            f"({int(k.parent_atom[1:])}-{int(k.child_atom[1:])} {_render(k.node_id)})"
            for k in kids
        )
        return f"{node.ccd}{sub}"

    return _render(root.node_id)


def build_chai1_covalent_restraints(
    target_n624_1based: int,
    glycan_chain: str = "C",
    protein_chain: str = "A",
) -> str:
    """Build Chai-1 covalent protein-glycan restraint CSV linking A:N<idx>@ND2 <-> <glycan_chain>@C1."""
    header = (
        "chainA,res_idxA,chainB,res_idxB,connection_type,confidence,"
        "min_distance_angstrom,max_distance_angstrom,comment,restraint_id"
    )
    row = (
        f"{protein_chain},N{int(target_n624_1based)}@ND2,{glycan_chain},@C1,"
        "covalent,1.0,0.0,0.0,protein-glycan,bond1"
    )
    return f"{header}\n{row}\n"


def build_chai1_glyco_fasta(
    target_seq: str,
    target_n624_1based: int,
    glycoform: str | None,
    binder_seq: str | None,
) -> str:
    """Build Chai-1 FASTA input string with >protein|name=... and >glycan|... entries."""
    t_seq = _validate_target_asn(target_seq, target_n624_1based)
    lines: list[str] = [f">protein|name=target\n{t_seq}"]
    if binder_seq is not None:
        b_seq = binder_seq.strip().upper()
        if not b_seq:
            raise ValueError("binder_seq must not be empty when provided")
        lines.append(f">protein|name=binder\n{b_seq}")
    if glycoform is not None:
        glycan_str = format_chai1_glycan_tree(glycoform)
        lines.append(f">glycan|name=N{target_n624_1based}_{glycoform}\n{glycan_str}")
    return "\n".join(lines) + "\n"


def parse_boltz2_confidence(
    conf_data: Mapping[str, Any] | str | Path,
    *,
    bare: bool = False,
    binder_chain_idx: int = 1,
    target_chain_idx: int = 0,
) -> dict[str, float]:
    """Parse Boltz-2 `confidence_*_model_0.json` using `pair_chains_iptm` (never global covalent iptm)."""
    if isinstance(conf_data, (str, Path)):
        dat = json.loads(Path(conf_data).read_text(encoding="utf-8"))
    else:
        dat = dict(conf_data)

    pair = dat.get("pair_chains_iptm") or {}
    b_key = str(binder_chain_idx)
    t_key = str(target_chain_idx)

    def _pair_val(i_k: str, j_k: str) -> float | None:
        if isinstance(pair, Mapping):
            row = pair.get(i_k)
            if isinstance(row, Mapping) and j_k in row and row[j_k] is not None:
                return float(row[j_k])
        elif isinstance(pair, Sequence):
            ii, jj = int(i_k), int(j_k)
            if ii < len(pair) and jj < len(pair[ii]) and pair[ii][jj] is not None:
                return float(pair[ii][jj])
        return None

    vs_tgt_vals = [v for v in (_pair_val(b_key, t_key), _pair_val(t_key, b_key)) if v is not None]
    vs_target = (sum(vs_tgt_vals) / len(vs_tgt_vals)) if vs_tgt_vals else float(dat.get("protein_iptm", dat.get("iptm", 0.0)))

    vs_gly_list: list[float] = []
    if not bare:
        if isinstance(pair, Mapping):
            b_row = pair.get(b_key)
            if isinstance(b_row, Mapping):
                for ck, val in b_row.items():
                    if ck not in (b_key, t_key) and val is not None:
                        rev = _pair_val(ck, b_key)
                        vs_gly_list.append(0.5 * (float(val) + rev) if rev is not None else float(val))
        elif isinstance(pair, Sequence) and binder_chain_idx < len(pair):
            for ck_i, val in enumerate(pair[binder_chain_idx]):
                if ck_i not in (binder_chain_idx, target_chain_idx) and val is not None:
                    rev = _pair_val(str(ck_i), b_key)
                    vs_gly_list.append(0.5 * (float(val) + rev) if rev is not None else float(val))

    vs_gly_max = max(vs_gly_list) if vs_gly_list else 0.0
    vs_gly_mean = (sum(vs_gly_list) / len(vs_gly_list)) if vs_gly_list else 0.0
    # Binder-centric ipTM: max over binder-target and binder-glycan when glycosylated; binder-target when bare.
    if bare:
        binder_iptm = vs_target
    else:
        all_partners = [vs_target] + vs_gly_list
        binder_iptm = max(all_partners) if all_partners else vs_target

    return {
        "boltz2_binder_iptm": float(binder_iptm),
        "boltz2_vs_target_iptm": float(vs_target),
        "boltz2_vs_glycan_iptm": float(vs_gly_max),
        "boltz2_vs_glycan_iptm_mean": float(vs_gly_mean),
        "boltz2_global_iptm": float(dat.get("iptm", 0.0)),
        "boltz2_complex_plddt": float(dat.get("complex_plddt", 0.0)),
    }


def parse_chai1_scores(
    scores_obj: Mapping[str, Any] | str | Path,
    *,
    bare: bool = False,
    binder_chain_idx: int = 1,
    target_chain_idx: int = 0,
) -> dict[str, float]:
    """Parse Chai-1 `scores.model_idx_0.npz` (or dict) extracting binder-vs-target/glycan ipTM."""
    if isinstance(scores_obj, (str, Path)):
        import numpy as np

        with np.load(str(scores_obj), allow_pickle=False) as npz:
            dat: dict[str, Any] = {k: npz[k] for k in npz.files}
    else:
        dat = dict(scores_obj)

    def _scalar(key: str, default: float = 0.0) -> float:
        v = dat.get(key)
        if v is None:
            return default
        if hasattr(v, "flat"):
            return float(v.flat[0])
        if isinstance(v, (list, tuple)):
            return float(v[0])
        return float(v)

    pair = dat.get("per_chain_pair_iptm")
    if pair is not None and hasattr(pair, "tolist"):
        pair = pair.tolist()
    if isinstance(pair, list) and pair and isinstance(pair[0], list) and pair[0] and isinstance(pair[0][0], list):
        pair = pair[0]  # strip leading batch dim [1, C, C]

    vs_target = _scalar("iptm", 0.0)
    vs_gly_list: list[float] = []
    if isinstance(pair, list) and len(pair) > max(binder_chain_idx, target_chain_idx):
        a_b = float(pair[binder_chain_idx][target_chain_idx])
        b_a = float(pair[target_chain_idx][binder_chain_idx])
        vs_target = 0.5 * (a_b + b_a)
        if not bare:
            for ci in range(len(pair[binder_chain_idx])):
                if ci not in (binder_chain_idx, target_chain_idx):
                    v1 = float(pair[binder_chain_idx][ci])
                    v2 = float(pair[ci][binder_chain_idx])
                    vs_gly_list.append(0.5 * (v1 + v2))

    vs_gly_max = max(vs_gly_list) if vs_gly_list else 0.0
    binder_iptm = vs_target if bare else max([vs_target] + vs_gly_list)
    return {
        "chai1_binder_iptm": float(binder_iptm),
        "chai1_vs_target_iptm": float(vs_target),
        "chai1_vs_glycan_iptm": float(vs_gly_max),
        "chai1_global_iptm": _scalar("iptm", 0.0),
        "chai1_ptm": _scalar("ptm", 0.0),
    }


def evaluate_reglyco_glycan_binder(
    v2_frac17: float | None,
    glycan_contacts_45: int | None,
    *,
    max_frac17: float = 0.30,
    min_contacts: int = 8,
) -> int:
    """Un-inverted ReGlyco rule for glycan-binders: low outer-arm clash AND confirmed glycan contact."""
    if v2_frac17 is None or glycan_contacts_45 is None:
        return 0
    if math.isnan(float(v2_frac17)):
        return 0
    return int(float(v2_frac17) <= max_frac17 and int(glycan_contacts_45) >= min_contacts)


# ---------------- 3. Sequence Hygiene & Guard Validators ----------------
def ubiquitin_seq_id(seq: str) -> float:
    """Compute global sequence identity (0..1) against human Ubiquitin (76 aa)."""
    clean = seq.strip().upper()
    if not clean:
        return 0.0
    return float(difflib.SequenceMatcher(None, clean, HUMAN_UBIQUITIN_SEQ, autojunk=False).ratio())


def _max_hydropatch_run(seq: str) -> int:
    """Return longest consecutive run of hydrophobic residues (FILVWY)."""
    hydro = frozenset("FILVWY")
    best = 0
    cur = 0
    for aa in seq:
        if aa in hydro:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _net_charge(seq: str) -> int:
    """Compute nominal net charge (K + R - D - E) at neutral pH."""
    return seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")


def validate_glyco_binder_seq(
    seq: str,
    sequence_track: str,
    max_ala_frac: float = 0.25,
    max_hydropatch_limit: int = 5,
) -> dict[str, Any]:
    """Validate canonical AAs, 0 Cys, HydroPatch<=limit (default 5 for beta-lectin cores), net_charge in [-8,+8], 0 Pro/sequon, Ala<=0.25, and <0.70 Ubiquitin ID."""
    if sequence_track not in VALID_TRACKS:
        raise ValueError(f"Unknown sequence_track {sequence_track!r}; expected {sorted(VALID_TRACKS)}")
    clean = seq.strip().upper()
    violations: list[str] = []
    warnings: list[str] = []
    if not clean:
        return {
            "seq_ok": False,
            "binder_len": 0,
            "cys_cnt": 0,
            "pro_cnt": 0,
            "sequon_cnt": 0,
            "ala_frac": 0.0,
            "max_hydropatch": 0,
            "net_charge": 0,
            "ubiquitin_seq_id": 0.0,
            "violations": ["empty_sequence"],
            "warnings": [],
        }

    non_canonical = sorted(set(clean) - CANONICAL_AAS)
    if non_canonical:
        violations.append(f"non_canonical:{''.join(non_canonical)}")

    cys_cnt = clean.count("C")
    pro_cnt = clean.count("P")
    sequon_cnt = len(SEQUON_LOOKAHEAD_RE.findall(clean))
    ala_frac = clean.count("A") / len(clean)
    max_hydropatch = _max_hydropatch_run(clean)
    net_charge = _net_charge(clean)
    ubq_id = ubiquitin_seq_id(clean)

    if cys_cnt > 0:
        violations.append(f"cys_cnt={cys_cnt}")
    if ubq_id >= MAX_UBIQUITIN_SEQ_ID:
        violations.append(f"ubiquitin_seq_id={ubq_id:.3f}>={MAX_UBIQUITIN_SEQ_ID:.2f}")
    if max_hydropatch > max_hydropatch_limit:
        violations.append(f"max_hydropatch={max_hydropatch}>{max_hydropatch_limit}")
    if not (-8 <= net_charge <= 8):
        violations.append(f"net_charge={net_charge}_outside_[-8,+8]")

    # Enforce 0 Cys, 0 Pro, 0 N-X-S/T sequons, and Ala <= max_ala_frac strictly across ALL tracks (including rfd4_raw).
    if pro_cnt > 0:
        violations.append(f"pro_cnt={pro_cnt}")
    if sequon_cnt > 0:
        violations.append(f"sequon_cnt={sequon_cnt}")
    if ala_frac > max_ala_frac:
        violations.append(f"ala_frac={ala_frac:.3f}>{max_ala_frac:.2f}")

    return {
        "seq_ok": len(violations) == 0,
        "binder_len": len(clean),
        "cys_cnt": cys_cnt,
        "pro_cnt": pro_cnt,
        "sequon_cnt": sequon_cnt,
        "ala_frac": ala_frac,
        "max_hydropatch": max_hydropatch,
        "net_charge": net_charge,
        "ubiquitin_seq_id": ubq_id,
        "violations": violations,
        "warnings": warnings,
    }


# ---------------- 4. Geometry, Stereochemistry & Interface Scorers ----------------
def _iter_atoms(atom_container: Any) -> list[dict[str, Any]]:
    """Normalize Biotite AtomArray or synthetic atom list/dict into uniform heavy-atom dicts."""
    if atom_container is None:
        return []
    if hasattr(atom_container, "coord") and hasattr(atom_container, "atom_name"):
        # Biotite AtomArray or matching duck-typed object
        n = len(atom_container.coord)
        out: list[dict[str, Any]] = []
        elements = getattr(atom_container, "element", None)
        chains = getattr(atom_container, "chain_id", None)
        res_ids = getattr(atom_container, "res_id", None)
        res_names = getattr(atom_container, "res_name", None)
        atom_names = atom_container.atom_name
        coords = atom_container.coord
        for i in range(n):
            aname = str(atom_names[i]).strip()
            elem = str(elements[i]).strip().upper() if elements is not None else aname[:1].upper()
            if elem == "H" or (elem == "" and aname.startswith("H")):
                continue
            xyz = coords[i]
            out.append(
                {
                    "chain_id": str(chains[i]).strip() if chains is not None else "A",
                    "res_id": int(res_ids[i]) if res_ids is not None else 1,
                    "res_name": str(res_names[i]).strip().upper() if res_names is not None else "UNK",
                    "atom_name": aname,
                    "element": elem or aname[:1].upper(),
                    "coord": (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                }
            )
        return out

    out = []
    for item in atom_container:
        if isinstance(item, Mapping):
            aname = str(item.get("atom_name", "")).strip()
            elem = str(item.get("element", aname[:1])).strip().upper()
            if elem == "H" or (elem == "" and aname.startswith("H")):
                continue
            xyz = item["coord"]
            out.append(
                {
                    "chain_id": str(item.get("chain_id", "A")).strip(),
                    "res_id": int(item.get("res_id", 1)),
                    "res_name": str(item.get("res_name", "UNK")).strip().upper(),
                    "atom_name": aname,
                    "element": elem or aname[:1].upper(),
                    "coord": (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                }
            )
    return out


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _angle_deg(
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    """Angle p1-p2-p3 in degrees (vertex at p2)."""
    v1 = (p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2])
    v2 = (p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2])
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    cos_t = max(-1.0, min(1.0, sum(a * b for a, b in zip(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _smallest_eigvec_3x3(cov: list[list[float]]) -> tuple[float, float, float]:
    """Jacobi eigensolver for a 3x3 symmetric matrix; returns eigenvector of smallest eigenvalue."""
    a = [[float(cov[i][j]) for j in range(3)] for i in range(3)]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(40):
        p, q, best = 0, 1, abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(a[i][j]) > best:
                p, q, best = i, j, abs(a[i][j])
        if best < 1e-12:
            break
        if abs(a[p][p] - a[q][q]) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(theta), math.sin(theta)
        app = c * c * a[p][p] - 2.0 * s * c * a[p][q] + s * s * a[q][q]
        aqq = s * s * a[p][p] + 2.0 * s * c * a[p][q] + c * c * a[q][q]
        a[p][q] = a[q][p] = 0.0
        a[p][p], a[q][q] = app, aqq
        for r in range(3):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(3):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq
    min_idx = min(range(3), key=lambda idx: a[idx][idx])
    return (v[0][min_idx], v[1][min_idx], v[2][min_idx])


def _plane_out_of_plane_rmsd(coords: Sequence[tuple[float, float, float]]) -> float:
    """Out-of-plane RMSD (Å) relative to the best-fit plane through coords."""
    if len(coords) < 4:
        return 0.0
    try:
        import numpy as np

        pts = np.asarray(coords, dtype=np.float64)
        centered = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        normal = vt[-1]
        dists = centered @ normal
        return float(np.sqrt(np.mean(dists * dists)))
    except ImportError:
        n = len(coords)
        mx = sum(p[0] for p in coords) / n
        my = sum(p[1] for p in coords) / n
        mz = sum(p[2] for p in coords) / n
        centered = [(p[0] - mx, p[1] - my, p[2] - mz) for p in coords]
        cov = [[0.0, 0.0, 0.0] for _ in range(3)]
        for x, y, z in centered:
            vec = (x, y, z)
            for i in range(3):
                for j in range(3):
                    cov[i][j] += vec[i] * vec[j]
        normal = _smallest_eigvec_3x3(cov)
        dists = [c[0] * normal[0] + c[1] * normal[1] + c[2] * normal[2] for c in centered]
        return math.sqrt(sum(d * d for d in dists) / n)


def _cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm3(a: tuple[float, float, float]) -> float:
    return math.sqrt(_dot3(a, a))


def _cremer_pople_pucker(
    o5_c1_c2_c3_c4_c5: Sequence[tuple[float, float, float]],
) -> tuple[float, float]:
    """Compute Cremer-Pople (1975) total puckering amplitude Q (A) and polar angle theta (deg in [0, 180]).

    Ring order MUST be (O5, C1, C2, C3, C4, C5):
      - Ideal D-sugar 4C1 chair -> theta ~ 0 deg (theta <= 45 deg, Q >= 0.35 A).
      - Ideal L-Fuc   1C4 chair -> theta ~ 180 deg (theta >= 135 deg, Q >= 0.35 A).
    """
    if len(o5_c1_c2_c3_c4_c5) != 6:
        return 0.0, float("nan")
    mx = sum(p[0] for p in o5_c1_c2_c3_c4_c5) / 6.0
    my = sum(p[1] for p in o5_c1_c2_c3_c4_c5) / 6.0
    mz = sum(p[2] for p in o5_c1_c2_c3_c4_c5) / 6.0
    rel = [(p[0] - mx, p[1] - my, p[2] - mz) for p in o5_c1_c2_c3_c4_c5]
    rp = tuple(
        sum(rel[j][k] * math.sin(2.0 * math.pi * j / 6.0) for j in range(6))
        for k in range(3)
    )
    rpp = tuple(
        sum(rel[j][k] * math.cos(2.0 * math.pi * j / 6.0) for j in range(6))
        for k in range(3)
    )
    n_vec = _cross3(rp, rpp)  # type: ignore[arg-type]
    n_len = _norm3(n_vec)
    if n_len < 1e-9:
        return 0.0, float("nan")
    n_hat = (n_vec[0] / n_len, n_vec[1] / n_len, n_vec[2] / n_len)
    z = [_dot3(r, n_hat) for r in rel]
    q2_cos = math.sqrt(1.0 / 3.0) * sum(z[j] * math.cos(4.0 * math.pi * j / 6.0) for j in range(6))
    q2_sin = -math.sqrt(1.0 / 3.0) * sum(z[j] * math.sin(4.0 * math.pi * j / 6.0) for j in range(6))
    q2 = math.hypot(q2_cos, q2_sin)
    q3 = math.sqrt(1.0 / 6.0) * sum((1.0 if (j % 2 == 0) else -1.0) * z[j] for j in range(6))
    q_tot = math.hypot(q2, q3)
    theta_deg = math.degrees(math.atan2(q2, q3))
    return float(q_tot), float(theta_deg)


def _signed_c1_anomer_score(
    o5: tuple[float, float, float],
    c1: tuple[float, float, float],
    c2: tuple[float, float, float],
    x_partner: tuple[float, float, float],
) -> float:
    """Normalized signed volume dot((O5-C1) x (C2-C1), X-C1) / (|O5-C1||C2-C1||X-C1|).

    With standard clockwise Haworth ring (O5, C1, C2, C3, C4, C5):
      - beta-D (NAG, BMA, GAL) in 4C1: > +0.15
      - alpha-D (MAN)          in 4C1: < -0.15
      - alpha-L (FUC)          in 1C4: > +0.15
    """
    vo5 = _sub3(o5, c1)
    vc2 = _sub3(c2, c1)
    vx = _sub3(x_partner, c1)
    denom = _norm3(vo5) * _norm3(vc2) * _norm3(vx)
    if denom < 1e-9:
        return 0.0
    return float(_dot3(_cross3(vo5, vc2), vx) / denom)


EXPECTED_SUGAR_STEREO: dict[str, tuple[str, int]] = {
    # ccd: (expected_chair, expected_signed_c1_sign: +1 or -1)
    "NAG": ("4C1", +1),  # beta-D-GlcNAc
    "BMA": ("4C1", +1),  # beta-D-Man
    "GAL": ("4C1", +1),  # beta-D-Gal
    "MAN": ("4C1", -1),  # alpha-D-Man
    "FUC": ("1C4", +1),  # alpha-L-Fuc
}


def check_glycan_stereochemistry(
    atom_array: Any,
    asn_res_id: int,
    expected_n_sugars: int,
) -> dict[str, Any]:
    """Validate N-glycan covalent attachment, O1 removal, bonds/angles, Cremer-Pople (Q, theta), and signed C1 anomer."""
    atoms = _iter_atoms(atom_array)
    reasons: list[str] = []

    asn_atoms: dict[str, tuple[float, float, float]] = {}
    for at in atoms:
        if at["chain_id"] == "A" and at["res_id"] == int(asn_res_id) and at["res_name"] == "ASN":
            asn_atoms[at["atom_name"]] = at["coord"]

    sugars: dict[tuple[str, int, str], dict[str, tuple[float, float, float]]] = {}
    for at in atoms:
        if at["res_name"] in SUGAR_CCDS:
            key = (at["chain_id"], at["res_id"], at["res_name"])
            sugars.setdefault(key, {})[at["atom_name"]] = at["coord"]

    n_sugars = len(sugars)
    n_sugars_ok = n_sugars == int(expected_n_sugars)
    if not n_sugars_ok:
        reasons.append(f"n_sugars={n_sugars}!=expected_{expected_n_sugars}")

    o1_leak_ok = True
    for key, amap in sugars.items():
        if "O1" in amap:
            o1_leak_ok = False
            reasons.append(f"O1_leaving_atom_leak_{key}")

    if "CG" not in asn_atoms or "ND2" not in asn_atoms:
        reasons.append(f"missing_ASN_{asn_res_id}_CG_or_ND2")
        return {
            "glyco_stereo_ok": 0,
            "n_sugars": n_sugars,
            "expected_n_sugars": int(expected_n_sugars),
            "n_sugars_ok": n_sugars_ok,
            "o1_leak_ok": o1_leak_ok,
            "asn_c1_angle_deg": float("nan"),
            "angle_ok": False,
            "strict_angle_ok": False,
            "bond_lengths_a": [],
            "min_bond_a": float("nan"),
            "max_bond_a": float("nan"),
            "bonds_ok": False,
            "strict_bonds_ok": False,
            "min_ring_pucker_rmsd_a": float("nan"),
            "min_cp_q_a": float("nan"),
            "pucker_ok": False,
            "cp_pucker_ok": False,
            "anomer_ok": False,
            "cp_details": {},
            "anomer_details": {},
            "reasons": reasons,
        }

    # Find reducing-end R1 sugar (closest C1 to ASN:ND2).
    nd2_xyz = asn_atoms["ND2"]
    cg_xyz = asn_atoms["CG"]
    r1_key: tuple[str, int, str] | None = None
    r1_nd2_c1 = float("inf")
    for key, amap in sugars.items():
        if "C1" in amap:
            d = _dist(nd2_xyz, amap["C1"])
            if d < r1_nd2_c1:
                r1_nd2_c1 = d
                r1_key = key

    if r1_key is None:
        reasons.append("missing_reducing_sugar_C1")
        return {
            "glyco_stereo_ok": 0,
            "n_sugars": n_sugars,
            "expected_n_sugars": int(expected_n_sugars),
            "n_sugars_ok": n_sugars_ok,
            "o1_leak_ok": o1_leak_ok,
            "asn_c1_angle_deg": float("nan"),
            "angle_ok": False,
            "strict_angle_ok": False,
            "bond_lengths_a": [],
            "min_bond_a": float("nan"),
            "max_bond_a": float("nan"),
            "bonds_ok": False,
            "strict_bonds_ok": False,
            "min_ring_pucker_rmsd_a": float("nan"),
            "min_cp_q_a": float("nan"),
            "pucker_ok": False,
            "cp_pucker_ok": False,
            "anomer_ok": False,
            "cp_details": {},
            "anomer_details": {},
            "reasons": reasons,
        }

    r1_c1 = sugars[r1_key]["C1"]
    angle_deg = _angle_deg(cg_xyz, nd2_xyz, r1_c1)
    angle_ok = 110.0 <= angle_deg <= 130.0
    strict_angle_ok = angle_ok
    if not angle_ok:
        reasons.append(f"asn_cg_nd2_c1_angle={angle_deg:.2f}_outside_[110,130]")

    # Verify covalent bond lengths AND record exocyclic partner coordinate X for signed C1 anomer check.
    bond_lengths: list[float] = [r1_nd2_c1]
    partner_xyz_by_sugar: dict[tuple[str, int, str], tuple[float, float, float]] = {r1_key: nd2_xyz}
    for key, amap in sugars.items():
        if key == r1_key:
            continue
        if "C1" not in amap:
            bond_lengths.append(float("inf"))
            reasons.append(f"missing_C1_in_{key}")
            continue
        c1_xyz = amap["C1"]
        best_d = float("inf")
        best_o_xyz: tuple[float, float, float] | None = None
        for o_key, o_amap in sugars.items():
            if o_key == key:
                continue
            for oname in GLYCOSIDIC_ACCEPTOR_ATOMS:
                if oname in o_amap:
                    d = _dist(c1_xyz, o_amap[oname])
                    if d < best_d:
                        best_d = d
                        best_o_xyz = o_amap[oname]
        bond_lengths.append(best_d)
        if best_o_xyz is not None:
            partner_xyz_by_sugar[key] = best_o_xyz

    min_bond = min(bond_lengths) if bond_lengths else float("nan")
    max_bond = max(bond_lengths) if bond_lengths else float("nan")
    bonds_ok = bool(bond_lengths) and all(1.35 <= d <= 1.55 for d in bond_lengths)
    strict_bonds_ok = bonds_ok
    if not bonds_ok:
        reasons.append(f"glycosidic_bond_range=[{min_bond:.3f},{max_bond:.3f}]_outside_[1.35,1.55]")

    # Verify non-planar pyranose puckering (out-of-plane RMSD >= 0.15 A + Cremer-Pople chair (Q, theta))
    # AND signed C1 anomeric chirality (beta-D: NAG/BMA/GAL, alpha-D: MAN, alpha-L: FUC).
    pucker_rmsds: list[float] = []
    cp_qs: list[float] = []
    cp_pucker_ok = bool(sugars)
    anomer_ok = bool(sugars)
    cp_details: dict[str, dict[str, float | str]] = {}
    anomer_details: dict[str, dict[str, float | int | bool]] = {}

    cp_order = ("O5", "C1", "C2", "C3", "C4", "C5")
    for key, amap in sugars.items():
        ch_id, res_id, ccd = key
        klabel = f"{ch_id}:{res_id}:{ccd}"
        ring_coords = [amap[an] for an in PYRANOSE_RING_ATOMS if an in amap]
        if len(ring_coords) != 6:
            reasons.append(f"incomplete_pyranose_ring_{key}")
            pucker_rmsds.append(0.0)
            cp_qs.append(0.0)
            cp_pucker_ok = False
            anomer_ok = False
            continue
        pucker_rmsds.append(_plane_out_of_plane_rmsd(ring_coords))
        q_val, theta_deg = _cremer_pople_pucker([amap[an] for an in cp_order])
        cp_qs.append(q_val)
        exp_chair, exp_sign = EXPECTED_SUGAR_STEREO.get(ccd, ("4C1", +1))
        chair_match = (
            (not math.isnan(theta_deg))
            and q_val >= 0.35
            and ((theta_deg <= 45.0) if exp_chair == "4C1" else (theta_deg >= 135.0))
        )
        cp_details[klabel] = {"Q": q_val, "theta_deg": theta_deg, "expected": exp_chair}
        if not chair_match:
            cp_pucker_ok = False
            reasons.append(f"cp_pucker_fail_{klabel}(Q={q_val:.3f},theta={theta_deg:.1f},exp={exp_chair})")

        x_xyz = partner_xyz_by_sugar.get(key)
        if x_xyz is None:
            anomer_ok = False
            anomer_details[klabel] = {"score": 0.0, "expected_sign": exp_sign, "ok": False}
            reasons.append(f"missing_anomer_partner_{klabel}")
        else:
            ascore = _signed_c1_anomer_score(amap["O5"], amap["C1"], amap["C2"], x_xyz)
            a_ok = (ascore >= 0.15) if exp_sign > 0 else (ascore <= -0.15)
            anomer_details[klabel] = {"score": ascore, "expected_sign": exp_sign, "ok": a_ok}
            if not a_ok:
                anomer_ok = False
                reasons.append(f"c1_anomer_fail_{klabel}(score={ascore:.3f},exp_sign={exp_sign:+d})")

    min_pucker = min(pucker_rmsds) if pucker_rmsds else 0.0
    min_cp_q = min(cp_qs) if cp_qs else 0.0
    pucker_ok = bool(pucker_rmsds) and all(r >= 0.15 for r in pucker_rmsds) and cp_pucker_ok
    if min_pucker < 0.15:
        reasons.append(f"min_ring_pucker_rmsd={min_pucker:.3f}<0.15")

    stereo_ok = int(n_sugars_ok and o1_leak_ok and angle_ok and bonds_ok and pucker_ok and anomer_ok)
    return {
        "glyco_stereo_ok": stereo_ok,
        "n_sugars": n_sugars,
        "expected_n_sugars": int(expected_n_sugars),
        "n_sugars_ok": n_sugars_ok,
        "o1_leak_ok": o1_leak_ok,
        "asn_c1_angle_deg": angle_deg,
        "angle_ok": angle_ok,
        "strict_angle_ok": strict_angle_ok,
        "bond_lengths_a": bond_lengths,
        "min_bond_a": min_bond,
        "max_bond_a": max_bond,
        "bonds_ok": bonds_ok,
        "strict_bonds_ok": strict_bonds_ok,
        "min_ring_pucker_rmsd_a": min_pucker,
        "min_cp_q_a": min_cp_q,
        "pucker_ok": pucker_ok,
        "cp_pucker_ok": cp_pucker_ok,
        "anomer_ok": anomer_ok,
        "cp_details": cp_details,
        "anomer_details": anomer_details,
        "reasons": reasons,
    }


def _fibonacci_sphere(n_points: int = 96) -> list[tuple[float, float, float]]:
    pts: list[tuple[float, float, float]] = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_points):
        y = 1.0 - (i / float(max(1, n_points - 1))) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        pts.append((math.cos(theta) * r, y, math.sin(theta) * r))
    return pts


_SPHERE_96 = _fibonacci_sphere(96)


def _shrake_rupley_subset_sasa_vec(
    all_atoms: Sequence[dict[str, Any]],
    subset_indices: Sequence[int],
    probe_radius: float = 1.4,
) -> list[float]:
    """Deterministic per-atom Shrake-Rupley SASA fallback when Biotite is unavailable locally."""
    if not subset_indices:
        return []
    radii = [VDW_RADII.get(at["element"], 1.70) + probe_radius for at in all_atoms]
    coords = [at["coord"] for at in all_atoms]
    out: list[float] = []
    n_pts = len(_SPHERE_96)
    for idx in subset_indices:
        ri = radii[idx]
        ci = coords[idx]
        neighbors = [
            j
            for j, cj in enumerate(coords)
            if j != idx and _dist(ci, cj) < (ri + radii[j])
        ]
        exposed = 0
        for sx, sy, sz in _SPHERE_96:
            px = ci[0] + ri * sx
            py = ci[1] + ri * sy
            pz = ci[2] + ri * sz
            occluded = False
            for j in neighbors:
                cj = coords[j]
                rj = radii[j]
                dx, dy, dz = px - cj[0], py - cj[1], pz - cj[2]
                if dx * dx + dy * dy + dz * dz < rj * rj:
                    occluded = True
                    break
            if not occluded:
                exposed += 1
        out.append(4.0 * math.pi * ri * ri * (exposed / n_pts))
    return out


def _compute_glycan_sasa_biotite_or_fallback(
    target_list: Sequence[dict[str, Any]],
    glycan_list: Sequence[dict[str, Any]],
    binder_list: Sequence[dict[str, Any]],
    raw_target: Any,
    raw_glycan: Any,
    raw_binder: Any,
) -> tuple[list[float], list[float]]:
    """Compute per-atom (glycan_sasa_free_vec, glycan_sasa_bound_vec) via Biotite sasa(1.4 A) or fallback."""
    if not glycan_list:
        return [], []
    try:
        import biotite.structure as bs
        import numpy as np

        if (
            isinstance(raw_glycan, bs.AtomArray)
            and (raw_target is None or isinstance(raw_target, bs.AtomArray))
            and (raw_binder is None or isinstance(raw_binder, bs.AtomArray))
        ):
            g_arr = raw_glycan[raw_glycan.element != "H"]
            parts_free = [g_arr]
            if raw_target is not None and len(raw_target) > 0:
                t_arr = raw_target[raw_target.element != "H"]
                parts_free = [t_arr, g_arr]
                n_t = len(t_arr)
            else:
                n_t = 0
            free_arr = bs.concatenate(parts_free) if len(parts_free) > 1 else parts_free[0]
            sasa_free_atoms = bs.sasa(free_arr, probe_radius=1.4, point_number=200)
            s_free_vec = [
                0.0 if math.isnan(float(x)) else float(x)
                for x in sasa_free_atoms[n_t : n_t + len(g_arr)]
            ]

            if raw_binder is not None and len(raw_binder) > 0:
                b_arr = raw_binder[raw_binder.element != "H"]
                bound_arr = bs.concatenate([free_arr, b_arr])
                sasa_bound_atoms = bs.sasa(bound_arr, probe_radius=1.4, point_number=200)
                s_bound_vec = [
                    0.0 if math.isnan(float(x)) else float(x)
                    for x in sasa_bound_atoms[n_t : n_t + len(g_arr)]
                ]
            else:
                s_bound_vec = list(s_free_vec)
            return s_free_vec, s_bound_vec
    except ImportError:
        pass

    free_atoms = list(target_list) + list(glycan_list)
    g_start = len(target_list)
    g_indices = list(range(g_start, g_start + len(glycan_list)))
    s_free_vec = _shrake_rupley_subset_sasa_vec(free_atoms, g_indices, probe_radius=1.4)
    bound_atoms = free_atoms + list(binder_list)
    s_bound_vec = _shrake_rupley_subset_sasa_vec(bound_atoms, g_indices, probe_radius=1.4)
    return s_free_vec, s_bound_vec


def _identify_stem_sugar_keys(
    sugar_keys: Sequence[tuple[str, int, str]],
) -> set[tuple[str, int, str]]:
    """Identify R1-R3/R_FUC stem sugar keys (reducing core up through first BMA + FUC)."""
    ordered = sorted(sugar_keys, key=lambda k: (k[0], k[1]))
    stem: set[tuple[str, int, str]] = set()
    bma_seen = False
    for key in ordered:
        rname = key[2]
        if rname == "FUC":
            stem.add(key)
        elif not bma_seen and rname in ("NAG", "BMA"):
            stem.add(key)
            if rname == "BMA":
                bma_seen = True
        elif not bma_seen and len(stem) < 3:
            stem.add(key)
    return stem


def compute_glycan_interface_metrics(
    target_atoms: Any,
    glycan_atoms: Any,
    binder_atoms: Any,
) -> dict[str, Any]:
    """Compute glycan contacts, H-bonds, CH-pi, buried stem polars, delta-RASA, and Sushi4 rim metrics."""
    t_list = _iter_atoms(target_atoms)
    g_list = _iter_atoms(glycan_atoms)
    b_list = _iter_atoms(binder_atoms)

    # 1. Binder heavy atoms within 4.5 A of any glycan heavy atom + unique sugars contacted.
    glycan_contacts_45 = 0
    for bat in b_list:
        if any(_dist(bat["coord"], gat["coord"]) <= 4.5 for gat in g_list):
            glycan_contacts_45 += 1

    sugar_groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for gat in g_list:
        sugar_groups.setdefault((gat["chain_id"], gat["res_id"], gat["res_name"]), []).append(gat)

    n_sugars_contacted = 0
    for grp in sugar_groups.values():
        if any(_dist(gat["coord"], bat["coord"]) <= 4.5 for gat in grp for bat in b_list):
            n_sugars_contacted += 1

    # 2. Polar H-bond proxies (binder N/O to sugar O/N <= 3.5 A).
    glycan_hbonds_35 = 0
    binder_polars = [bat for bat in b_list if bat["element"] in ("N", "O")]
    for bat in binder_polars:
        for gat in g_list:
            if gat["element"] in ("N", "O") and _dist(bat["coord"], gat["coord"]) <= 3.5:
                glycan_hbonds_35 += 1

    # 3. CH-pi bonus contacts (non-gating: TRP/TYR/PHE centroid <= 5.0 A of sugar centroid & ring-normal tilt <= 35 deg).
    def _ring_centroid_and_normal(pts: Sequence[tuple[float, float, float]]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        n = len(pts)
        cent = (
            sum(p[0] for p in pts) / n,
            sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n,
        )
        cov = [[0.0, 0.0, 0.0] for _ in range(3)]
        for p in pts:
            dx, dy, dz = p[0] - cent[0], p[1] - cent[1], p[2] - cent[2]
            v = (dx, dy, dz)
            for r_i in range(3):
                for c_i in range(3):
                    cov[r_i][c_i] += v[r_i] * v[c_i]
        return cent, _smallest_eigvec_3x3(cov)

    sugar_rings: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for grp in sugar_groups.values():
        ring_pts = [at["coord"] for at in grp if at["atom_name"] in PYRANOSE_RING_ATOMS]
        pts = ring_pts if len(ring_pts) >= 4 else [at["coord"] for at in grp]
        if len(pts) >= 3:
            sugar_rings.append(_ring_centroid_and_normal(pts))

    binder_res_groups: dict[tuple[str, int, str], dict[str, tuple[float, float, float]]] = {}
    for bat in b_list:
        binder_res_groups.setdefault(
            (bat["chain_id"], bat["res_id"], bat["res_name"]), {}
        )[bat["atom_name"]] = bat["coord"]

    cos_tilt_cut = math.cos(math.radians(35.0))
    ch_pi_contacts = 0
    for (_, _, rname), amap in binder_res_groups.items():
        if rname not in AROMATIC_RING_ATOMS:
            continue
        ring_pts = [amap[an] for an in AROMATIC_RING_ATOMS[rname] if an in amap]
        if len(ring_pts) < 4:
            continue
        acent, anorm = _ring_centroid_and_normal(ring_pts)
        if any(
            _dist(acent, scent) <= 5.0 and abs(_dot3(anorm, snorm)) >= cos_tilt_cut
            for scent, snorm in sugar_rings
        ):
            ch_pi_contacts += 1

    # 4. Glycan SASA burial (SASA_free - SASA_bound, 1.4 A probe) + unsatisfied buried stem polars.
    sasa_free_vec, sasa_bound_vec = _compute_glycan_sasa_biotite_or_fallback(
        t_list, g_list, b_list, target_atoms, glycan_atoms, binder_atoms
    )
    sasa_free = sum(sasa_free_vec)
    sasa_bound = sum(sasa_bound_vec)
    delta_rasa = max(0.0, sasa_free - sasa_bound)

    stem_keys = _identify_stem_sugar_keys(list(sugar_groups.keys()))
    unsat_buried_stem_polars = 0
    for idx, gat in enumerate(g_list):
        key = (gat["chain_id"], gat["res_id"], gat["res_name"])
        if key not in stem_keys or gat["element"] not in ("N", "O"):
            continue
        sf = sasa_free_vec[idx] if idx < len(sasa_free_vec) else 0.0
        sb = sasa_bound_vec[idx] if idx < len(sasa_bound_vec) else 0.0
        is_buried_by_binder = (sf - sb) >= 1.0 and sb <= 5.0
        if not is_buried_by_binder:
            continue
        has_hbond = any(_dist(gat["coord"], bat["coord"]) <= 3.5 for bat in binder_polars)
        if not has_hbond:
            unsat_buried_stem_polars += 1

    # 5. Sushi4 peptide rim contacts: both distinct target residues AND target heavy atoms <= 4.5 A.
    target_res_groups: dict[tuple[str, int, str], list[tuple[float, float, float]]] = {}
    sushi4_rim_atoms = 0
    for tat in t_list:
        target_res_groups.setdefault(
            (tat["chain_id"], tat["res_id"], tat["res_name"]), []
        ).append(tat["coord"])
        if any(_dist(tat["coord"], bat["coord"]) <= 4.5 for bat in b_list):
            sushi4_rim_atoms += 1

    sushi4_rim_residues = 0
    for t_coords in target_res_groups.values():
        if any(_dist(tc, bat["coord"]) <= 4.5 for tc in t_coords for bat in b_list):
            sushi4_rim_residues += 1

    return {
        "glycan_contacts_45": glycan_contacts_45,
        "n_sugars_contacted": n_sugars_contacted,
        "glycan_hbonds_35": glycan_hbonds_35,
        "ch_pi_contacts": ch_pi_contacts,
        "unsat_buried_stem_polars": unsat_buried_stem_polars,
        "glycan_sasa_free": sasa_free,
        "glycan_sasa_bound": sasa_bound,
        "glycan_delta_rasa": delta_rasa,
        "sushi4_rim_residues": sushi4_rim_residues,
        "sushi4_rim_atoms": sushi4_rim_atoms,
        "sushi4_rim_contacts": sushi4_rim_residues,
    }


def _d0_protein(n_valid: int) -> float:
    return max(1.0, 1.24 * (max(n_valid, 27) - 15) ** (1.0 / 3.0) - 1.8)


def _d0_glycan(n_valid: int) -> float:
    """Fixed ligand-style d0 (2.0 A) so per-heavy-atom glycan tokens never inflate d0."""
    return 2.0


def _directed_ipsae(
    pae: Sequence[Sequence[float]],
    src_idx: Sequence[int],
    dst_idx: Sequence[int],
    cutoff: float,
    ligand_d0: bool,
) -> float:
    if not src_idx or not dst_idx:
        return 0.0
    best = 0.0
    d0_fn = _d0_glycan if ligand_d0 else _d0_protein
    for i in src_idx:
        row_i = pae[i]
        vals = [float(row_i[j]) for j in dst_idx if float(row_i[j]) < cutoff]
        if not vals:
            continue
        d0 = max(1.0, d0_fn(len(vals)))
        score = sum(1.0 / (1.0 + (v / d0) ** 2) for v in vals) / len(vals)
        if score > best:
            best = score
    return float(best)


def compute_ipsae_from_pae(
    pae_matrix: Any,
    binder_idx: Sequence[int],
    target_idx: Sequence[int],
    glycan_idx: Sequence[int],
    cutoff: float = 10.0,
) -> dict[str, float]:
    """Compute glyco_ipSAE_total (binder vs target+glycan) and glyco_ipSAE_glycan (binder vs glycan)."""
    if hasattr(pae_matrix, "tolist"):
        pae = pae_matrix.tolist()
    else:
        pae = [list(r) for r in pae_matrix]

    b_idx = [int(i) for i in binder_idx]
    t_idx = [int(i) for i in target_idx]
    g_idx = [int(i) for i in glycan_idx]
    tg_idx = t_idx + g_idx

    tot_bg = _directed_ipsae(pae, b_idx, tg_idx, cutoff=cutoff, ligand_d0=False)
    tot_gb = _directed_ipsae(pae, tg_idx, b_idx, cutoff=cutoff, ligand_d0=False)
    gly_bg = _directed_ipsae(pae, b_idx, g_idx, cutoff=cutoff, ligand_d0=True)
    gly_gb = _directed_ipsae(pae, g_idx, b_idx, cutoff=cutoff, ligand_d0=True)

    return {
        "glyco_ipSAE_total": min(tot_bg, tot_gb) if (b_idx and tg_idx) else 0.0,
        "glyco_ipSAE_total_max": max(tot_bg, tot_gb) if (b_idx and tg_idx) else 0.0,
        "glyco_ipSAE_glycan": min(gly_bg, gly_gb) if (b_idx and g_idx) else 0.0,
        "glyco_ipSAE_glycan_max": max(gly_bg, gly_gb) if (b_idx and g_idx) else 0.0,
    }


# ---------------- 5. Unbiased Oracle 1-5 Gate Evaluator & Breadth Classifier ----------------
def _as_float(row: Mapping[str, object], key: str) -> float | None:
    val = row.get(key)
    if val is None or val == "":
        return None
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def _as_int(row: Mapping[str, object], key: str) -> int | None:
    f = _as_float(row, key)
    return int(round(f)) if f is not None else None


def evaluate_glyco_gates(row: Mapping[str, object]) -> dict[str, Any]:
    """Evaluate Run-2 Tier-1 & Tier-2 N624-G01 Oracle 1-5 gates strictly matching N624_glyco_mc2_plan.md §6.1.

    Notes:
    - `ch_pi_contacts` is a non-gating secondary bonus metric (never rejects Tier-1/Tier-2).
    - `Oracle 3` (optional `Chai-1` finalist concordance) is strictly non-gating when absent.
    """
    o1_reasons: list[str] = []
    t2_o1_reasons: list[str] = []
    stereo = _as_int(row, "glyco_stereo_ok")
    g_iptm = _as_float(row, "glyco_ipTM")
    g_ipsae = _as_float(row, "glyco_ipSAE_glycan")
    g_ipsae_total = _as_float(row, "glyco_ipSAE_total")
    g_rmsd = _as_float(row, "glyco_core_rmsd")
    g_c45 = _as_int(row, "glycan_contacts_45")
    g_nsug = _as_int(row, "n_sugars_contacted")
    g_hb = _as_int(row, "glycan_hbonds_35")
    g_unsat = _as_int(row, "unsat_buried_stem_polars")
    g_drasa = _as_float(row, "glycan_delta_rasa")
    s4_rim_res = _as_int(row, "sushi4_rim_residues")
    if s4_rim_res is None:
        s4_rim_res = _as_int(row, "sushi4_rim_contacts")
    sc_val = _as_float(row, "sc_python")
    if sc_val is None:
        sc_val = _as_float(row, "sc_value")
    delta_e_tmol = _as_float(row, "delta_e_tmol")
    rg_f17 = _as_float(row, "reglyco_v2_frac17")

    # Post-tmol stereochemistry (§6.1: glyco_stereo_ok == 1 for Tier-1 & Tier-2)
    if stereo != 1:
        o1_reasons.append("glyco_stereo_ok!=1")
        t2_o1_reasons.append("glyco_stereo_ok!=1")
    # Composite affinity (§6.1: Tier-1 glyco_ipTM >= 0.60, Tier-2 >= 0.55)
    if g_iptm is None or g_iptm < 0.60:
        o1_reasons.append("glyco_ipTM<0.60")
    if g_iptm is None or g_iptm < 0.55:
        t2_o1_reasons.append("glyco_ipTM<0.55")
    # Overath PPI quality (§6.1: Tier-1 ipSAE_min >= 0.50, Tier-2 >= 0.40)
    if g_ipsae_total is None or g_ipsae_total < 0.50:
        o1_reasons.append("glyco_ipSAE_min<0.50")
    if g_ipsae_total is None or g_ipsae_total < 0.40:
        t2_o1_reasons.append("glyco_ipSAE_min<0.40")
    if g_ipsae is not None and g_ipsae < 0.25:
        o1_reasons.append("glyco_ipSAE_glycan<0.25")
    if g_ipsae is not None and g_ipsae < 0.20:
        t2_o1_reasons.append("glyco_ipSAE_glycan<0.20")
    # Holo pose fidelity (§6.1: Tier-1 <= 2.5 A, Tier-2 <= 3.0 A)
    if g_rmsd is None or g_rmsd > 2.5:
        o1_reasons.append("glyco_core_rmsd>2.5")
    if g_rmsd is None or g_rmsd > 3.0:
        t2_o1_reasons.append("glyco_core_rmsd>3.0")
    # Direct glycan contacts (§6.1: Tier-1 c45>=8 / n_sug>=2 / hb>=2 / unsat<=2; Tier-2 c45>=6 / unsat<=3)
    if g_c45 is None or g_c45 < 8:
        o1_reasons.append("glycan_contacts_45<8")
    if g_c45 is None or g_c45 < 6:
        t2_o1_reasons.append("glycan_contacts_45<6")
    if g_nsug is None or g_nsug < 2:
        o1_reasons.append("n_sugars_contacted<2")
        t2_o1_reasons.append("n_sugars_contacted<2")
    if g_hb is None or g_hb < 2:
        o1_reasons.append("glycan_hbonds_35<2")
        t2_o1_reasons.append("glycan_hbonds_35<2")
    if g_drasa is not None and g_drasa < 120.0:
        o1_reasons.append("glycan_delta_rasa<120.0")
    if g_unsat is None or g_unsat > 2:
        o1_reasons.append("unsat_buried_stem_polars>2")
    if g_unsat is None or g_unsat > 3:
        t2_o1_reasons.append("unsat_buried_stem_polars>3")

    # Composite Sushi4 rim (§6.1: Tier-1 = 6..14 residues, Tier-2 = 5..16 residues)
    if s4_rim_res is None or not (6 <= s4_rim_res <= 14):
        o1_reasons.append("sushi4_rim_residues_not_in_6..14")
    if s4_rim_res is None or not (5 <= s4_rim_res <= 16):
        t2_o1_reasons.append("sushi4_rim_residues_not_in_5..16")

    # Shape Complementarity (§6.1: Tier-1 >= 0.62, Tier-2 >= 0.58) when supplied
    if sc_val is not None:
        if sc_val < 0.62:
            o1_reasons.append("sc_python<0.62")
        if sc_val < 0.58:
            t2_o1_reasons.append("sc_python<0.58")

    # Paired tmol ΔE_tmol (§6.1: Tier-1 <= -8.0 REU, Tier-2 <= -5.0 REU) when supplied
    if delta_e_tmol is not None:
        if delta_e_tmol > -8.0:
            o1_reasons.append("delta_e_tmol>-8.0")
        if delta_e_tmol > -5.0:
            t2_o1_reasons.append("delta_e_tmol>-5.0")

    # Un-inverted ReGlyco outer-arm clearance (§6.1: Tier-1 <= 0.30 & c45>=8; Tier-2 <= 0.35 & c45>=6)
    if rg_f17 is not None:
        if evaluate_reglyco_glycan_binder(rg_f17, g_c45, max_frac17=0.30, min_contacts=8) != 1:
            o1_reasons.append("reglyco_fail")
        if evaluate_reglyco_glycan_binder(rg_f17, g_c45, max_frac17=0.35, min_contacts=6) != 1:
            t2_o1_reasons.append("reglyco_tier2_fail")

    oracle1_pass = int(len(o1_reasons) == 0)
    oracle1_tier2_pass = int(len(t2_o1_reasons) == 0)

    # Oracle 2: Assay-usable glycan selectivity (§6.1)
    # Tier-1: (delta_ipTM >= +0.20 OR (bare_ipTM <= 0.45 AND glyco_ipTM >= 0.65)) AND delta_ipSAE >= +0.15
    # Tier-2: (delta_ipTM >= +0.20 OR (bare_ipTM <= 0.45 AND glyco_ipTM >= 0.65)) AND delta_ipSAE >= +0.12
    o2_reasons: list[str] = []
    t2_o2_reasons: list[str] = []
    b_iptm = _as_float(row, "bare_ipTM")
    b_ipsae = _as_float(row, "bare_ipSAE")
    d_iptm = _as_float(row, "delta_ipTM")
    if d_iptm is None and g_iptm is not None and b_iptm is not None:
        d_iptm = g_iptm - b_iptm
    d_ipsae = _as_float(row, "delta_ipSAE")
    if d_ipsae is None and g_ipsae_total is not None and b_ipsae is not None:
        d_ipsae = g_ipsae_total - b_ipsae

    assay_usable_iptm = (
        (d_iptm is not None and d_iptm >= 0.20)
        or (b_iptm is not None and g_iptm is not None and b_iptm <= 0.45 and g_iptm >= 0.65)
    )
    if not assay_usable_iptm:
        msg = "assay_selectivity_fail(delta_ipTM<0.20_and_not_bare<=0.45_glyco>=0.65)"
        o2_reasons.append(msg)
        t2_o2_reasons.append(msg)
    if d_ipsae is None or d_ipsae < 0.15:
        o2_reasons.append("delta_ipSAE<0.15")
    if d_ipsae is None or d_ipsae < 0.12:
        t2_o2_reasons.append("delta_ipSAE<0.12")
    oracle2_pass = int(len(o2_reasons) == 0)
    oracle2_tier2_pass = int(len(t2_o2_reasons) == 0)

    # Oracle 3: Optional Finalist Cross-Oracle (Chai-1; strictly non-gating when absent per §6.1!)
    o3_reasons: list[str] = []
    c_iptm = _as_float(row, "cross_glyco_ipTM")
    c_rmsd = _as_float(row, "cross_core_rmsd")
    c_diptm = _as_float(row, "cross_delta_ipTM")
    if c_diptm is None and c_iptm is not None:
        c_bare = _as_float(row, "cross_bare_ipTM")
        if c_bare is not None:
            c_diptm = c_iptm - c_bare
    if c_iptm is not None:
        if c_iptm < 0.55:
            o3_reasons.append("cross_glyco_ipTM<0.55")
        if c_rmsd is not None and c_rmsd > 3.0:
            o3_reasons.append("cross_core_rmsd>3.0")
        if c_diptm is not None and c_diptm < 0.15:
            o3_reasons.append("cross_delta_ipTM<0.15")
    oracle3_pass = int(len(o3_reasons) == 0)

    # Oracle 5: Monomer self-fold + Intact clash + Arm2 glyco retention + N523/N767 decoys + His6 (§6.1)
    o5_reasons: list[str] = []
    t2_o5_reasons: list[str] = []
    m_plddt = _as_float(row, "mono_plddt")
    m_rmsd = _as_float(row, "mono_rmsd")
    intact_ok = _as_int(row, "intact_clash_ok")
    a2_iptm = _as_float(row, "arm2_glyco_ipTM")
    a2_c45 = _as_int(row, "arm2_glycan_contacts")
    d_n523 = _as_float(row, "decoy_n523_iptm")
    d_n767 = _as_float(row, "decoy_n767_iptm")
    histag_p = _as_int(row, "histag_pass")

    if m_plddt is None or m_plddt < 80.0:
        o5_reasons.append("mono_plddt<80.0")
        t2_o5_reasons.append("mono_plddt<80.0")
    if m_rmsd is None or m_rmsd > 2.0:
        o5_reasons.append("mono_rmsd>2.0")
    if intact_ok != 1:
        o5_reasons.append("intact_clash_ok!=1")
        t2_o5_reasons.append("intact_clash_ok!=1")
    if a2_iptm is None or a2_iptm < 0.50:
        o5_reasons.append("arm2_glyco_ipTM<0.50")
    if a2_iptm is None or a2_iptm < 0.45:
        t2_o5_reasons.append("arm2_glyco_ipTM<0.45")
    if a2_c45 is None or a2_c45 < 6:
        o5_reasons.append("arm2_glycan_contacts<6")
    if d_n523 is not None and d_n523 > 0.35:
        o5_reasons.append("decoy_n523_iptm>0.35")
    if d_n523 is not None and d_n523 > 0.40:
        t2_o5_reasons.append("decoy_n523_iptm>0.40")
    if d_n767 is not None and d_n767 > 0.35:
        o5_reasons.append("decoy_n767_iptm>0.35")
    if d_n767 is not None and d_n767 > 0.40:
        t2_o5_reasons.append("decoy_n767_iptm>0.40")
    if histag_p is not None and histag_p != 1:
        o5_reasons.append("histag_pass!=1")
    oracle5_pass = int(len(o5_reasons) == 0)
    oracle5_tier2_pass = int(len(t2_o5_reasons) == 0)

    tier1_pass = int(oracle1_pass and oracle2_pass and oracle3_pass and oracle5_pass)
    tier2_pass = int(oracle1_tier2_pass and oracle2_tier2_pass and oracle3_pass and oracle5_tier2_pass)
    tier = "tier1" if tier1_pass else ("tier2" if tier2_pass else "fail")
    return {
        "delta_ipTM": d_iptm,
        "delta_ipSAE": d_ipsae,
        "cross_delta_ipTM": c_diptm,
        "oracle1_pass": oracle1_pass,
        "oracle1_tier2_pass": oracle1_tier2_pass,
        "oracle2_pass": oracle2_pass,
        "oracle2_tier2_pass": oracle2_tier2_pass,
        "oracle3_pass": oracle3_pass,
        "oracle5_pass": oracle5_pass,
        "oracle5_tier2_pass": oracle5_tier2_pass,
        "tier1_pass": tier1_pass,
        "tier2_pass": tier2_pass,
        "tier": tier,
        "all_oracles_pass": tier1_pass,
        "oracle1_reasons": o1_reasons,
        "oracle1_tier2_reasons": t2_o1_reasons,
        "oracle2_reasons": o2_reasons,
        "oracle2_tier2_reasons": t2_o2_reasons,
        "oracle3_reasons": o3_reasons,
        "oracle5_reasons": o5_reasons,
        "oracle5_tier2_reasons": t2_o5_reasons,
    }


def classify_breadth(passing_glycoforms: Sequence[str]) -> str:
    """Classify pan-glycoform breadth across {A1G0F, A3G0F, A4G2F, A3G0} without filtering out broad binders."""
    unique_forms = {g.strip() for g in passing_glycoforms if g and g.strip()}
    if {"A1G0F", "A3G0F", "A4G2F", "A3G0"} <= unique_forms:
        return "pan_glyco_all"
    if {"A1G0F", "A3G0F", "A4G2F"} <= unique_forms:
        return "pan_glyco_fuc"
    if len(unique_forms) >= 2:
        return "partial_broad"
    if len(unique_forms) == 1:
        return "single_selective"
    return "none"


# ---------------- 6. CLI Subcommands ----------------
def _lineage_dict(
    row: Mapping[str, str],
    *,
    campaign_id: str,
    cycle: str,
    glycoform: str,
    n_predicted_structures: int,
) -> dict[str, Any]:
    seq = str(row.get("sequence", "")).strip().upper()
    track = str(row.get("sequence_track", "ligandmpnn")).strip()
    return {
        "campaign_id": row.get("campaign_id") or campaign_id,
        "cycle": row.get("cycle") or cycle,
        "arm": row.get("arm") or "glyco",
        "target_glycoform": row.get("target_glycoform") or glycoform,
        "source_backbone": row.get("source_backbone", ""),
        "sequence_track": track,
        "design_id": row.get("design_id", ""),
        "binder_len": len(seq) if seq else row.get("binder_len", 0),
        "sequence": seq,
        "cys_cnt": seq.count("C") if seq else row.get("cys_cnt", 0),
        "pro_cnt": seq.count("P") if seq else row.get("pro_cnt", 0),
        "sequon_cnt": len(SEQUON_LOOKAHEAD_RE.findall(seq)) if seq else row.get("sequon_cnt", 0),
        "n_predicted_structures": n_predicted_structures,
    }


def cmd_prep_target_jsons(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_seq = Path(args.target_fasta).read_text(encoding="utf-8").splitlines()
    seq = "".join(ln.strip() for ln in target_seq if ln.strip() and not ln.startswith(">"))
    forms = [g.strip() for g in args.glycoforms.split(",") if g.strip()]
    written = 0
    for gf in forms:
        gf_arg = None if gf.lower() in {"bare", "none"} else gf
        name = f"target_{gf}"
        payload = build_af3_glyco_json(
            name=name,
            target_seq=seq,
            target_n624_1based=args.n_pos,
            glycoform=gf_arg,
            binder_seq=None,
            target_msa_json=args.msa_json,
            seed=args.seed,
        )
        (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written += 1
    LOG.info("prep_target_jsons wrote %d JSON files to %s", written, out_dir)
    return 0


def _prep_af3_inputs_common(args: argparse.Namespace, *, bare_negative: bool) -> int:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_lines = Path(args.target_fasta).read_text(encoding="utf-8").splitlines()
    t_seq = "".join(ln.strip() for ln in seq_lines if ln.strip() and not ln.startswith(">"))
    rows = read_tsv(Path(args.designs_tsv))
    manifest: list[dict[str, Any]] = []
    for row in rows:
        did = row["design_id"]
        b_seq = row["sequence"].strip().upper()
        track = row.get("sequence_track", "ligandmpnn")
        v = validate_glyco_binder_seq(b_seq, track)
        if not v["seq_ok"]:
            LOG.warning("Skipping %s due to sequence violations: %s", did, v["violations"])
            continue
        gf = None if bare_negative else (row.get("target_glycoform") or args.glycoform)
        jname = f"{did}_bare" if bare_negative else did
        payload = build_af3_glyco_json(
            name=jname,
            target_seq=t_seq,
            target_n624_1based=args.n_pos,
            glycoform=gf,
            binder_seq=b_seq,
            target_msa_json=args.msa_json,
            seed=args.seed,
        )
        (out_dir / f"{jname}.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
        manifest.append(
            _lineage_dict(
                row,
                campaign_id=args.campaign_id,
                cycle=args.cycle,
                glycoform="bare" if bare_negative else str(gf),
                n_predicted_structures=1,
            )
        )
    if args.manifest_tsv:
        write_tsv(Path(args.manifest_tsv), manifest, LINEAGE_COLS)
    LOG.info("Wrote %d AF3 JSON inputs to %s (bare=%s)", len(manifest), out_dir, bare_negative)
    return 0


def cmd_prep_af3_refold(args: argparse.Namespace) -> int:
    return _prep_af3_inputs_common(args, bare_negative=False)


def cmd_prep_bare_neg(args: argparse.Namespace) -> int:
    return _prep_af3_inputs_common(args, bare_negative=True)


def cmd_prep_boltz2(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_lines = Path(args.target_fasta).read_text(encoding="utf-8").splitlines()
    t_seq = "".join(ln.strip() for ln in seq_lines if ln.strip() and not ln.startswith(">"))
    rows = read_tsv(Path(args.designs_tsv))
    written = 0
    for row in rows:
        did = row["design_id"]
        b_seq = row["sequence"].strip().upper()
        gf = None if args.bare else (row.get("target_glycoform") or args.glycoform)
        yml = build_boltz2_glyco_yaml(t_seq, args.n_pos, gf, binder_seq=b_seq)
        suffix = "_bare.yaml" if args.bare else ".yaml"
        (out_dir / f"{did}{suffix}").write_text(str(yml), encoding="utf-8")
        written += 1
    LOG.info("prep_boltz2 wrote %d YAML files to %s", written, out_dir)
    return 0


def extract_af3_chain_iptms(
    summary: Mapping[str, Any],
    *,
    bare: bool = False,
) -> dict[str, float]:
    """Extract binder chain B ipTM (chain_iptm[1]) and chain_pair_iptm breakdown."""
    chain_iptm = summary.get("chain_iptm") or []
    binder_iptm = (
        float(chain_iptm[1]) if len(chain_iptm) >= 2 else float(summary.get("iptm", 0.0))
    )
    pair = summary.get("chain_pair_iptm") or []
    vs_target = (
        float(pair[1][0])
        if len(pair) >= 2 and len(pair[1]) >= 1 and pair[1][0] is not None
        else binder_iptm
    )
    if not bare and len(pair) >= 2 and len(pair[1]) > 2:
        gly_vals = [float(x) for x in pair[1][2:] if x is not None]
        vs_gly_max = max(gly_vals) if gly_vals else 0.0
        vs_gly_mean = (sum(gly_vals) / len(gly_vals)) if gly_vals else 0.0
    else:
        vs_gly_max = 0.0
        vs_gly_mean = 0.0
    return {
        "glyco_ipTM": binder_iptm,
        "glyco_binder_vs_target_iptm": vs_target,
        "glyco_binder_vs_glycan_iptm": vs_gly_max,
        "glyco_binder_vs_glycan_iptm_mean": vs_gly_mean,
    }


def resolve_af3_run_files(
    af3_dir: Path,
    design_id: str,
    *,
    bare: bool = False,
) -> tuple[Path, Path, Path] | None:
    """Resolve AF3 v3.0.1 lowercase output dir/files with fallback to exact design_id."""
    if bare:
        candidates = [
            f"{design_id.lower()}_bare",
            f"{design_id}_bare",
            design_id.lower(),
            design_id,
        ]
    else:
        candidates = [design_id.lower(), design_id]
    seen: set[str] = set()
    for prefix in candidates:
        if prefix in seen:
            continue
        seen.add(prefix)
        d = af3_dir / prefix
        s_p = d / f"{prefix}_summary_confidences.json"
        c_p = d / f"{prefix}_confidences.json"
        m_p = d / f"{prefix}_model.cif"
        if s_p.exists() and c_p.exists() and m_p.exists():
            return s_p, c_p, m_p
    return None


def _extract_ca_coords(atom_container: Any) -> list[tuple[float, float, float]]:
    atoms = _iter_atoms(atom_container)
    by_res: list[tuple[int, tuple[float, float, float]]] = []
    seen_res: set[int] = set()
    for at in atoms:
        if at["atom_name"] == "CA" and at["res_id"] not in seen_res:
            seen_res.add(at["res_id"])
            by_res.append((at["res_id"], at["coord"]))
    by_res.sort(key=lambda x: x[0])
    return [c for _, c in by_res]


def _jacobi_largest_eigvec_4x4(mat: list[list[float]]) -> list[float]:
    a = [[float(mat[i][j]) for j in range(4)] for i in range(4)]
    v = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for _ in range(60):
        p, q, best = 0, 1, 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                if abs(a[i][j]) > best:
                    p, q, best = i, j, abs(a[i][j])
        if best < 1e-12:
            break
        theta = (
            math.pi / 4.0
            if abs(a[p][p] - a[q][q]) < 1e-15
            else 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
        )
        c, s = math.cos(theta), math.sin(theta)
        app = c * c * a[p][p] - 2.0 * s * c * a[p][q] + s * s * a[q][q]
        aqq = s * s * a[p][p] + 2.0 * s * c * a[p][q] + c * c * a[q][q]
        a[p][q] = a[q][p] = 0.0
        a[p][p], a[q][q] = app, aqq
        for r in range(4):
            if r != p and r != q:
                arp, arq = a[r][p], a[r][q]
                a[r][p] = a[p][r] = c * arp - s * arq
                a[r][q] = a[q][r] = s * arp + c * arq
        for r in range(4):
            vrp, vrq = v[r][p], v[r][q]
            v[r][p] = c * vrp - s * vrq
            v[r][q] = s * vrp + c * vrq
    max_idx = max(range(4), key=lambda idx: a[idx][idx])
    return [v[r][max_idx] for r in range(4)]


def compute_core_ca_rmsd(
    pred_tgt_atoms: Any,
    pred_bnd_atoms: Any,
    design_tgt_atoms: Any,
    design_bnd_atoms: Any,
) -> float:
    """Superpose predicted target A CA onto design target A CA and return binder B CA RMSD."""
    p_tgt = _extract_ca_coords(pred_tgt_atoms)
    q_tgt = _extract_ca_coords(design_tgt_atoms)
    p_bnd = _extract_ca_coords(pred_bnd_atoms)
    q_bnd = _extract_ca_coords(design_bnd_atoms)
    if not p_tgt or len(p_tgt) != len(q_tgt) or not p_bnd or len(p_bnd) != len(q_bnd):
        return float("nan")

    try:
        import numpy as np

        P = np.asarray(p_tgt, dtype=np.float64)
        Q = np.asarray(q_tgt, dtype=np.float64)
        pc, qc = P.mean(0), Q.mean(0)
        U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
        R = U @ D @ Vt
        PB = np.asarray(p_bnd, dtype=np.float64)
        QB = np.asarray(q_bnd, dtype=np.float64)
        pb_aligned = (PB - pc) @ R + qc
        return float(np.sqrt(np.mean(np.sum((pb_aligned - QB) ** 2, axis=1))))
    except ImportError:
        n = len(p_tgt)
        pc = tuple(sum(pt[k] for pt in p_tgt) / n for k in range(3))
        qc = tuple(sum(qt[k] for qt in q_tgt) / n for k in range(3))
        S = [[0.0, 0.0, 0.0] for _ in range(3)]
        for pt, qt in zip(p_tgt, q_tgt):
            for i in range(3):
                for j in range(3):
                    S[i][j] += (pt[i] - pc[i]) * (qt[j] - qc[j])
        Sxx, Sxy, Sxz = S[0]
        Syx, Syy, Syz = S[1]
        Szx, Szy, Szz = S[2]
        N_mat = [
            [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
            [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
            [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
            [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
        ]
        qw, qx, qy, qz = _jacobi_largest_eigvec_4x4(N_mat)
        # Note: R maps P_centered -> Q_centered as column vector; transpose for row-vector @ R.
        R = [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qz * qw), 2 * (qx * qz - qy * qw)],
            [2 * (qx * qy - qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qx * qw)],
            [2 * (qx * qz + qy * qw), 2 * (qy * qz - qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
        sq_sum = 0.0
        for pb, qb in zip(p_bnd, q_bnd):
            dx, dy, dz = pb[0] - pc[0], pb[1] - pc[1], pb[2] - pc[2]
            ax = dx * R[0][0] + dy * R[1][0] + dz * R[2][0] + qc[0]
            ay = dx * R[0][1] + dy * R[1][1] + dz * R[2][1] + qc[1]
            az = dx * R[0][2] + dy * R[1][2] + dz * R[2][2] + qc[2]
            sq_sum += (ax - qb[0]) ** 2 + (ay - qb[1]) ** 2 + (az - qb[2]) ** 2
        return math.sqrt(sq_sum / len(p_bnd))


def count_asn_sidechain_contacts(
    target_atoms: Any,
    binder_atoms: Any,
    asn_res_id: int,
    cutoff: float = 4.5,
) -> int:
    """Count binder residues with >=1 heavy atom within cutoff A of A:ASN<asn_res_id> sidechain."""
    t_list = _iter_atoms(target_atoms)
    b_list = _iter_atoms(binder_atoms)
    sc_coords = [
        at["coord"]
        for at in t_list
        if at["chain_id"] == "A"
        and at["res_id"] == int(asn_res_id)
        and at["atom_name"] not in ("N", "CA", "C", "O")
    ]
    if not sc_coords or not b_list:
        return 0
    contacted_res: set[tuple[str, int]] = set()
    for bat in b_list:
        if any(_dist(bat["coord"], sc) <= cutoff for sc in sc_coords):
            contacted_res.add((bat["chain_id"], bat["res_id"]))
    return len(contacted_res)


def _resolve_design_struct_path(row: Mapping[str, str], design_dir: str | None, did: str) -> Path | None:
    raw = str(row.get("design_struct") or row.get("design_pdb") or "").strip()
    if raw and Path(raw).exists():
        return Path(raw)
    if design_dir:
        dd = Path(design_dir)
        for cand in (dd / f"{did}.cif", dd / f"{did}.pdb", dd / f"{did.lower()}.cif", dd / f"{did.lower()}.pdb"):
            if cand.exists():
                return cand
    return None


def cmd_score_af3_dir(args: argparse.Namespace) -> int:
    import biotite.structure as bs
    import biotite.structure.io as bsio
    import numpy as np

    rows = read_tsv(Path(args.designs_tsv))
    af3_dir = Path(args.af3_dir)
    bare_mode = bool(getattr(args, "bare", False))
    design_dir = getattr(args, "design_dir", None)
    scored: list[dict[str, Any]] = []
    for row in rows:
        did = row["design_id"]
        gf = "bare" if bare_mode else (row.get("target_glycoform") or args.glycoform)
        expected_sugars = 0 if bare_mode else (len(GLYCOFORM_TREES[gf]) if gf in GLYCOFORM_TREES else 0)
        resolved = resolve_af3_run_files(af3_dir, did, bare=bare_mode)
        out_row = _lineage_dict(
            row,
            campaign_id=args.campaign_id,
            cycle=args.cycle,
            glycoform=gf,
            n_predicted_structures=1 if resolved is not None else 0,
        )
        if resolved is None:
            scored.append(out_row)
            continue

        sum_path, conf_path, cif_path = resolved
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        conf = json.loads(conf_path.read_text(encoding="utf-8"))
        arr = bsio.load_structure(str(cif_path))
        if isinstance(arr, bs.AtomArrayStack):
            arr = arr[0]
        arr = arr[arr.element != "H"]

        tgt = arr[arr.chain_id == "A"]
        bnd = arr[arr.chain_id == "B"]
        iptms = extract_af3_chain_iptms(summary, bare=bare_mode)

        pae = np.asarray(conf["pae"], dtype=np.float64)
        token_chains = conf.get("token_chain_ids") or []
        if token_chains:
            b_idx = [i for i, c in enumerate(token_chains) if c == "B"]
            t_idx = [i for i, c in enumerate(token_chains) if c == "A"]
            g_idx = [i for i, c in enumerate(token_chains) if c not in ("A", "B")]
        else:
            n_t = int(bs.get_residue_count(tgt))
            n_b = int(bs.get_residue_count(bnd))
            t_idx = list(range(n_t))
            b_idx = list(range(n_t, n_t + n_b))
            g_idx = [] if bare_mode else list(range(n_t + n_b, len(pae)))

        if bare_mode:
            ipsae_vals = compute_ipsae_from_pae(pae, b_idx, t_idx, [])
            out_row.update(
                {
                    "bare_ipTM": iptms["glyco_ipTM"],
                    "bare_ipSAE": ipsae_vals["glyco_ipSAE_total"],
                    "bare_nc45": count_asn_sidechain_contacts(tgt, bnd, args.n_pos),
                }
            )
            scored.append(out_row)
            continue

        gly = arr[np.isin(arr.chain_id, [chr(ord("C") + i) for i in range(expected_sugars)])]
        stereo = check_glycan_stereochemistry(arr, args.n_pos, expected_sugars)
        iface = compute_glycan_interface_metrics(tgt, gly, bnd)
        ipsae_vals = compute_ipsae_from_pae(pae, b_idx, t_idx, g_idx)

        core_rmsd = float("nan")
        d_path = _resolve_design_struct_path(row, design_dir, did)
        if d_path is not None:
            d_arr = bsio.load_structure(str(d_path))
            if isinstance(d_arr, bs.AtomArrayStack):
                d_arr = d_arr[0]
            d_arr = d_arr[d_arr.element != "H"]
            core_rmsd = compute_core_ca_rmsd(
                tgt,
                bnd,
                d_arr[d_arr.chain_id == "A"],
                d_arr[d_arr.chain_id == "B"],
            )

        out_row.update(
            {
                "glyco_stereo_ok": stereo["glyco_stereo_ok"],
                "glyco_ipTM": iptms["glyco_ipTM"],
                "glyco_binder_vs_target_iptm": iptms["glyco_binder_vs_target_iptm"],
                "glyco_binder_vs_glycan_iptm": iptms["glyco_binder_vs_glycan_iptm"],
                "glyco_binder_vs_glycan_iptm_mean": iptms["glyco_binder_vs_glycan_iptm_mean"],
                "glyco_ipSAE_total": ipsae_vals["glyco_ipSAE_total"],
                "glyco_ipSAE_glycan": ipsae_vals["glyco_ipSAE_glycan"],
                "glyco_core_rmsd": core_rmsd,
                "glycan_contacts_45": iface["glycan_contacts_45"],
                "n_sugars_contacted": iface["n_sugars_contacted"],
                "glycan_hbonds_35": iface["glycan_hbonds_35"],
                "ch_pi_contacts": iface["ch_pi_contacts"],
                "unsat_buried_stem_polars": iface["unsat_buried_stem_polars"],
                "glycan_delta_rasa": iface["glycan_delta_rasa"],
                "sushi4_rim_residues": iface["sushi4_rim_residues"],
                "sushi4_rim_atoms": iface["sushi4_rim_atoms"],
                "sushi4_rim_contacts": iface["sushi4_rim_contacts"],
            }
        )
        scored.append(out_row)

    bare_cols = LINEAGE_COLS + ["bare_ipTM", "bare_ipSAE", "bare_nc45"]
    write_tsv(Path(args.out_tsv), scored, bare_cols if bare_mode else SCORE_COLS)
    LOG.info("score_af3_dir wrote %d rows to %s (bare=%s)", len(scored), args.out_tsv, bare_mode)
    return 0


def cmd_summarize_cycle(args: argparse.Namespace) -> int:
    rows = read_tsv(Path(args.scored_tsv))
    by_design: dict[str, list[dict[str, Any]]] = {}
    evaluated: list[dict[str, Any]] = []
    for row in rows:
        gates = evaluate_glyco_gates(row)
        merged = dict(row)
        merged.update(gates)
        evaluated.append(merged)
        by_design.setdefault(row.get("design_id", ""), []).append(merged)

    summary_rows: list[dict[str, Any]] = []
    for did, grp in by_design.items():
        passing_forms = [
            str(r["target_glycoform"])
            for r in grp
            if int(r.get("all_oracles_pass", 0)) == 1
        ]
        breadth = classify_breadth(passing_forms)
        base = dict(grp[0])
        base["passing_glycoforms"] = ",".join(sorted(set(passing_forms)))
        base["breadth_class"] = breadth
        base["n_passing_glycoforms"] = len(set(passing_forms))
        summary_rows.append(base)

    cols = list(dict.fromkeys(SCORE_COLS + ["passing_glycoforms", "n_passing_glycoforms", "breadth_class"]))
    write_tsv(Path(args.out_tsv), summary_rows, cols)
    LOG.info("summarize_cycle wrote %d design summaries to %s", len(summary_rows), args.out_tsv)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage-2 Glyco-Epitope Benchmark Pipeline (N624-G01)")
    parser.add_argument("--seed", type=int, default=1, help="Deterministic random seed (default: 1)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tgt = sub.add_parser("prep_target_jsons", help="Prepare glycosylated & bare AF3 target JSONs")
    p_tgt.add_argument("--target-fasta", required=True)
    p_tgt.add_argument("--n-pos", type=int, default=51, help="1-based Asn index in target chain")
    p_tgt.add_argument("--glycoforms", default="A1G0F,A3G0F,A4G2F,bare")
    p_tgt.add_argument("--msa-json", default=None)
    p_tgt.add_argument("--out-dir", required=True)
    p_tgt.set_defaults(func=cmd_prep_target_jsons)

    for cmd_name, fn in (("prep_af3_refold", cmd_prep_af3_refold), ("prep_bare_neg", cmd_prep_bare_neg)):
        p_af = sub.add_parser(cmd_name, help=f"Prepare AF3 refold JSONs ({cmd_name})")
        p_af.add_argument("--designs-tsv", required=True)
        p_af.add_argument("--target-fasta", required=True)
        p_af.add_argument("--n-pos", type=int, default=51)
        p_af.add_argument("--glycoform", default="A1G0F")
        p_af.add_argument("--msa-json", default=None)
        p_af.add_argument("--campaign-id", default="N624-G01")
        p_af.add_argument("--cycle", default="cycle0")
        p_af.add_argument("--manifest-tsv", default=None)
        p_af.add_argument("--out-dir", required=True)
        p_af.set_defaults(func=fn)

    p_b2 = sub.add_parser("prep_boltz2", help="Prepare Boltz-2 YAML inputs")
    p_b2.add_argument("--designs-tsv", required=True)
    p_b2.add_argument("--target-fasta", required=True)
    p_b2.add_argument("--n-pos", type=int, default=51)
    p_b2.add_argument("--glycoform", default="A1G0F")
    p_b2.add_argument("--bare", action="store_true")
    p_b2.add_argument("--out-dir", required=True)
    p_b2.set_defaults(func=cmd_prep_boltz2)

    p_sc = sub.add_parser("score_af3_dir", help="Score completed AF3 glyco or bare refolds")
    p_sc.add_argument("--designs-tsv", required=True)
    p_sc.add_argument("--af3-dir", required=True)
    p_sc.add_argument("--design-dir", default=None, help="Optional dir of design PDB/CIFs for glyco_core_rmsd")
    p_sc.add_argument("--n-pos", type=int, default=51)
    p_sc.add_argument("--glycoform", default="A1G0F")
    p_sc.add_argument("--bare", action="store_true", help="Score Oracle-2 bare negative AF3 outputs")
    p_sc.add_argument("--campaign-id", default="N624-G01")
    p_sc.add_argument("--cycle", default="cycle0")
    p_sc.add_argument("--out-tsv", required=True)
    p_sc.set_defaults(func=cmd_score_af3_dir)

    p_sum = sub.add_parser("summarize_cycle", help="Evaluate Oracle 1-5 gates and breadth per design")
    p_sum.add_argument("--scored-tsv", required=True)
    p_sum.add_argument("--out-tsv", required=True)
    p_sum.set_defaults(func=cmd_summarize_cycle)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
