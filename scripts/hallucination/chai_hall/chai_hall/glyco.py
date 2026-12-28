"""Modular glycan & covalent-restraint helpers for Chai-1 (matching scripts/design/n624_glyco_bench.py).

Pure-Python (zero external runtime dependencies):
- GLYCOFORM_TREES: A1G0F, A3G0, A3G0F, A4G2F
- format_chai1_glycan_tree: Chai-1 >glycan| linkage string
- build_chai1_covalent_restraints: Chai-1 covalent bond CSV (A:N<pos>@ND2 <-> C:@C1)
- build_state_fasta / build_state_restraints: general N-state entity FASTA & restraint builders
"""
from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Sequence

SUGAR_RESNAMES: frozenset[str] = frozenset({"NAG", "BMA", "MAN", "FUC", "GAL"})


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

_A4G2F_NODES: tuple[SugarNode, ...] = _A3G0F_NODES + (
    SugarNode("R9", "NAG", "R5", "O6", "C1"),
    SugarNode("R10", "GAL", "R6", "O4", "C1"),
    SugarNode("R11", "GAL", "R8", "O4", "C1"),
)

GLYCOFORM_TREES: dict[str, tuple[SugarNode, ...]] = {
    "A1G0F": _A1G0F_NODES,
    "A3G0": _A3G0_NODES,
    "A3G0F": _A3G0F_NODES,
    "A4G2F": _A4G2F_NODES,
}


def format_chai1_glycan_tree(glycoform: str) -> str:
    """Format a GLYCOFORM_TREES entry into Chai-1 >glycan| linkage notation."""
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
    target_n_1based: int,
    glycan_chain: str = "C",
    protein_chain: str = "A",
    *,
    protein_atom: str = "ND2",
    glycan_atom: str = "C1",
    extra_bonds: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build Chai-1 covalent protein-glycan restraint CSV linking A:N<idx>@ND2 <-> <glycan_chain>@C1."""
    header = (
        "chainA,res_idxA,chainB,res_idxB,connection_type,confidence,"
        "min_distance_angstrom,max_distance_angstrom,comment,restraint_id"
    )
    rows = [
        f"{protein_chain},N{int(target_n_1based)}@{protein_atom},{glycan_chain},@{glycan_atom},"
        "covalent,1.0,0.0,0.0,protein-glycan,bond1"
    ]
    if extra_bonds:
        for idx, b in enumerate(extra_bonds, start=2):
            rows.append(
                f"{b['chainA']},{b['res_idxA']},{b['chainB']},{b['res_idxB']},"
                f"{b.get('connection_type', 'covalent')},{b.get('confidence', 1.0)},"
                f"{b.get('min_distance_angstrom', 0.0)},{b.get('max_distance_angstrom', 0.0)},"
                f"{b.get('comment', 'covalent')},{b.get('restraint_id', f'bond{idx}')}"
            )
    return header + "\n" + "\n".join(rows) + "\n"


def build_chai1_glyco_fasta(
    target_seq: str,
    target_n_1based: int,
    glycoform: str | None,
    binder_seq: str | None,
) -> str:
    """Build Chai-1 FASTA string with >protein|name=... and optional >glycan|... entries."""
    t_seq = target_seq.strip().upper()
    if not t_seq:
        raise ValueError("target_seq must not be empty")
    if not (1 <= int(target_n_1based) <= len(t_seq)):
        raise ValueError(f"target_n_1based={target_n_1based} out of range 1..{len(t_seq)}")
    if t_seq[int(target_n_1based) - 1] != "N":
        raise ValueError(f"target_seq[{target_n_1based}]={t_seq[int(target_n_1based) - 1]!r}, expected 'N'")

    lines: list[str] = [f">protein|name=target\n{t_seq}"]
    if binder_seq is not None:
        b_seq = binder_seq.strip().upper()
        if not b_seq:
            raise ValueError("binder_seq must not be empty when provided")
        lines.append(f">protein|name=binder\n{b_seq}")
    if glycoform is not None:
        glycan_str = format_chai1_glycan_tree(glycoform)
        lines.append(f">glycan|name=N{int(target_n_1based)}_{glycoform}\n{glycan_str}")
    return "\n".join(lines) + "\n"


def build_state_fasta(
    entities: Sequence[Mapping[str, Any]],
    seq_vars: Mapping[str, str] | None = None,
) -> str:
    """Render an arbitrary list of Chai-1 state entities to FASTA.

    Each entity dict supports:
      - type: "protein" | "glycan" | "ligand" | "rna" | "dna"
      - name: entity label (default chain/index)
      - sequence: literal sequence, OR "{var}" template, OR glycoform name when type=="glycan"
      - seq_ref: variable key into `seq_vars` (e.g. "binder", "target")
      - glycoform: optional key in GLYCOFORM_TREES (for type=="glycan")
    """
    vars_map = dict(seq_vars or {})
    lines: list[str] = []
    for idx, ent in enumerate(entities):
        etype = str(ent.get("type", "protein")).lower()
        name = str(ent.get("name") or f"chain{idx}")
        if etype == "glycan":
            gf = ent.get("glycoform")
            if gf is not None:
                val = format_chai1_glycan_tree(str(gf))
            else:
                val = str(ent["sequence"])
        else:
            ref = ent.get("seq_ref")
            if ref is not None:
                if ref not in vars_map:
                    raise KeyError(f"Missing sequence variable {ref!r} for entity {name!r}")
                val = str(vars_map[ref])
            else:
                raw = str(ent["sequence"])
                val = raw.format(**vars_map) if ("{" in raw and vars_map) else raw
        lines.append(f">{etype}|name={name}\n{val}")
    return "\n".join(lines) + "\n"


def build_state_restraints(restraints: Sequence[Mapping[str, Any]]) -> str | None:
    """Build Chai-1 restraint CSV from a list of restraint row dicts (or return None if empty)."""
    if not restraints:
        return None
    header = (
        "chainA,res_idxA,chainB,res_idxB,connection_type,confidence,"
        "min_distance_angstrom,max_distance_angstrom,comment,restraint_id"
    )
    rows: list[str] = []
    for idx, r in enumerate(restraints, start=1):
        rows.append(
            f"{r['chainA']},{r['res_idxA']},{r['chainB']},{r['res_idxB']},"
            f"{r.get('connection_type', 'covalent')},{r.get('confidence', 1.0)},"
            f"{r.get('min_distance_angstrom', 0.0)},{r.get('max_distance_angstrom', 0.0)},"
            f"{r.get('comment', 'restraint')},{r.get('restraint_id', f'bond{idx}')}"
        )
    return header + "\n" + "\n".join(rows) + "\n"
