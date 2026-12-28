"""Persistent hot-JAX AlphaFold 3 v3.0.1 predictor + general multistate JSON/MSA builder & subprocess fallback."""
from __future__ import annotations

import dataclasses
import datetime
import functools
import inspect
import json
import os
import pathlib
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .proposals import validate_binder_seq
from .scoring import extract_binder_iptm
from .structure import ComplexCoords, extract_token_coords, load_structure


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


@dataclasses.dataclass
class AF3Prediction:
    """Parsed AlphaFold 3 prediction output for one state."""

    state_name: str
    cif_path: Path
    summary: dict[str, Any]
    confidences: dict[str, Any]
    complex_coords: ComplexCoords
    pae: np.ndarray
    token_chain_ids: list[str]
    token_coords: np.ndarray | None
    iptm_binder: float
    wall_s: float = 0.0
    relax: dict[str, Any] | None = None  # tmol FastRelax meta when --fastrelax is on (ok, E_before, E_after, ca_rmsd, ...)


class AF3RunnerProtocol(Protocol):
    """Pluggable runner protocol implemented by AF3HotRunner, AF3SubprocessRunner, and test mocks."""

    def predict_json(
        self, payload: dict[str, Any], out_dir: Path, job_name: str
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        """Run AF3 on `payload` and return (cif_path, summary_confidences, confidences)."""
        ...


# ---------------- A3M MSA cropping & caching ----------------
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
    """Crop one A3M row to 0-based query columns [start, end), keeping interior insertions."""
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
    """Crop A3M text to query columns [start, end), dropping hits empty in window."""
    recs = parse_a3m(text)
    if not recs:
        return ""
    kept: list[str] = []
    for idx, (hdr, row) in enumerate(recs):
        cropped = crop_a3m_row(row, start, end)
        if idx == 0 or cropped.replace("-", "").upper():
            kept.append(f"{hdr}\n{cropped}")
    return "\n".join(kept) + "\n"


def insert_gap_in_a3m_row(row: str, cut_index: int, insert_seq: str, *, is_query: bool) -> str:
    """Split an A3M row at 0-based query column `cut_index` (0 <= cut_index <= query_len).

    For the query row (`is_query=True`), inserts `insert_seq` (uppercase); for every homolog row
    (`is_query=False`), inserts `'-' * len(insert_seq)` inside the split while preserving all
    flanking lowercase insertions verbatim.
    """
    ins = insert_seq.strip().upper()
    payload = ins if is_query else ("-" * len(ins))
    if cut_index < 0:
        raise ValueError(f"cut_index must be >= 0, got {cut_index}")
    if cut_index == 0:
        return payload + row
    out: list[str] = []
    col = 0
    inserted = False
    for ch in row:
        if ch.islower():
            out.append(ch)
            continue
        if col == cut_index and not inserted:
            out.append(payload)
            inserted = True
        out.append(ch)
        col += 1
    if not inserted:
        if col != cut_index:
            raise ValueError(f"A3M row match/gap columns ({col}) < cut_index ({cut_index})")
        out.append(payload)
    return "".join(out)


def build_domain_insertion_msa_fields(
    host_a3m: str,
    host_seq: str,
    cut_index: int,
    insert_seq: str,
    *,
    insert_a3m: str | None = None,
) -> tuple[str, str, list[Any]]:
    """Build AF3 `(unpairedMsa, pairedMsa, templates)` for domain insertion of `insert_seq` (L1+M2+L2) at `cut_index`.

    Splits every `host_a3m` (e.g. Gal3C) homolog row cleanly at 0-based query column `cut_index`
    and inserts `'-' * len(insert_seq)` inside the split so N- and C-terminal host halves remain
    aligned to their exact native columns. Optionally appends `insert_a3m` homologs padded with
    `'-' * cut_index` (left) and `'-' * (len(host_seq) - cut_index)` (right). Always enforces
    `pairedMsa=""` and `templates=[]`.
    """
    h_seq = host_seq.strip().upper()
    ins_seq = insert_seq.strip().upper()
    if not h_seq:
        raise ValueError("host_seq must not be empty")
    if not (0 <= int(cut_index) <= len(h_seq)):
        raise ValueError(f"cut_index={cut_index} out of range [0, {len(h_seq)}]")

    cut = int(cut_index)
    fusion_seq = h_seq[:cut] + ins_seq + h_seq[cut:]
    expected_cols = len(fusion_seq)
    recs = parse_a3m(host_a3m)
    if not recs:
        return f">query\n{fusion_seq}\n", "", []

    q_hdr, q_row = recs[0]
    q_match = "".join(c for c in q_row if not c.islower()).upper()
    if q_match != h_seq:
        raise ValueError(
            f"host_a3m query sequence (len={len(q_match)}) does not match host_seq (len={len(h_seq)})"
        )

    out_lines: list[str] = [f"{q_hdr}\n{fusion_seq}"]
    for hdr, row in recs[1:]:
        n_cols = sum(1 for ch in row if not ch.islower())
        if n_cols != len(h_seq):
            raise ValueError(
                f"Homolog {hdr} has {n_cols} match/gap columns != len(host_seq) {len(h_seq)}"
            )
        split_row = insert_gap_in_a3m_row(row, cut, ins_seq, is_query=False)
        n_new = sum(1 for ch in split_row if not ch.islower())
        if n_new != expected_cols:
            raise AssertionError(f"Internal error: split row cols {n_new} != {expected_cols}")
        out_lines.append(f"{hdr}\n{split_row}")

    if insert_a3m:
        ins_recs = parse_a3m(insert_a3m)
        left_pad = "-" * cut
        right_pad = "-" * (len(h_seq) - cut)
        for idx, (hdr, row) in enumerate(ins_recs):
            if idx == 0:
                continue
            n_cols = sum(1 for ch in row if not ch.islower())
            if n_cols != len(ins_seq):
                raise ValueError(
                    f"Insert homolog {hdr} has {n_cols} match/gap columns != len(insert_seq) {len(ins_seq)}"
                )
            out_lines.append(f"{hdr}\n{left_pad}{row}{right_pad}")

    return "\n".join(out_lines) + "\n", "", []


def extract_msa_fields(
    msa_json: Mapping[str, Any] | str | Path | None,
    target_seq: str,
    *,
    strip_paired: bool = True,
    strip_templates: bool = True,
) -> tuple[str, str, list[Any]]:
    """Extract (unpairedMsa, pairedMsa, templates) from a pre-cached AF3 JSON, cropping substrings.

    By default (`strip_paired=True`, `strip_templates=True`), `pairedMsa` is stripped to `""` and
    `templates` to `[]` to prevent cross-species paired-MSA receptor leakage into de novo designs.
    """
    t_seq = target_seq.strip().upper()
    if msa_json is None:
        return f">target\n{t_seq}\n", "", []

    if isinstance(msa_json, (str, Path)):
        payload = json.loads(Path(msa_json).read_text(encoding="utf-8"))
    else:
        payload = dict(msa_json)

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

    if not cached_seq or cached_seq == t_seq:
        return (
            raw_unpaired or f">target\n{t_seq}\n",
            "" if strip_paired else raw_paired,
            [] if strip_templates else raw_templates,
        )

    if t_seq in cached_seq:
        start = cached_seq.index(t_seq)
        end = start + len(t_seq)
        unpaired = crop_a3m(raw_unpaired, start, end) if raw_unpaired else f">target\n{t_seq}\n"
        if raw_unpaired:
            q_recs = parse_a3m(unpaired)
            if not q_recs or q_recs[0][1].upper() != t_seq:
                raise ValueError("Cropped unpairedMsa query row does not match target_seq")
        paired = "" if strip_paired else (crop_a3m(raw_paired, start, end) if raw_paired else "")
        return unpaired, paired, []

    raise ValueError(
        f"target_seq (len={len(t_seq)}) is neither exact match nor substring of "
        f"cached MSA sequence (len={len(cached_seq)})"
    )


# ---------------- AF3 Input JSON Builders ----------------
def _next_available_chain_ids(used: set[str], count: int) -> list[str]:
    out: list[str] = []
    for code in range(ord("C"), ord("Z") + 1):
        ch = chr(code)
        if ch not in used:
            out.append(ch)
            used.add(ch)
            if len(out) == count:
                return out
    for code in range(ord("A"), ord("Z") + 1):
        ch = chr(code)
        if ch not in used:
            out.append(ch)
            used.add(ch)
            if len(out) == count:
                return out
    raise ValueError("Exceeded 26 single-letter AF3 chain IDs")


def _nodes_from_glycan_spec(spec: Mapping[str, Any]) -> tuple[SugarNode, ...]:
    if spec.get("sugar_nodes"):
        return tuple(
            SugarNode(
                node_id=str(n["node_id"]),
                ccd=str(n["ccd"]),
                parent_id=str(n["parent_id"]),
                parent_atom=str(n["parent_atom"]),
                child_atom=str(n.get("child_atom", "C1")),
            )
            for n in spec["sugar_nodes"]
        )
    gf = str(spec["glycoform"])
    if gf not in GLYCOFORM_TREES:
        raise ValueError(f"Unknown glycoform {gf!r}; expected one of {sorted(GLYCOFORM_TREES)}")
    return GLYCOFORM_TREES[gf]


def state_glycan_chain_ids(state_spec: Mapping[str, Any]) -> list[str]:
    """Return ordered chain IDs corresponding strictly to `type == 'glycan'` entities in `state_spec`."""
    used: set[str] = set()
    glycan_cids: list[str] = []
    for ent in state_spec.get("chains") or []:
        etype = ent.get("type", "protein")
        if etype == "protein":
            used.add(str(ent["id"]))
        elif etype == "glycan":
            nodes = _nodes_from_glycan_spec(ent)
            glycan_cids.extend(_next_available_chain_ids(used, len(nodes)))
        elif etype == "ligand":
            cid = str(ent.get("id") or _next_available_chain_ids(used, 1)[0])
            used.add(cid)
    return glycan_cids


def build_state_af3_json(
    name: str,
    state_spec: Mapping[str, Any],
    protomer_seqs: Mapping[str, str],
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build an AF3 JSON dict (dialect='alphafold3', version=1) for an arbitrary StateSpec."""
    sequences: list[dict[str, Any]] = []
    bonded_pairs: list[list[list[Any]]] = []
    used_chains: set[str] = set()

    for ent in state_spec.get("chains") or []:
        etype = ent.get("type", "protein")
        if etype == "protein":
            cid = str(ent["id"])
            used_chains.add(cid)
            if ent.get("mutable"):
                pkey = str(ent.get("protomer") or cid)
                if pkey not in protomer_seqs:
                    if len(protomer_seqs) == 1:
                        pkey = next(iter(protomer_seqs))
                    else:
                        raise KeyError(f"Missing mutable protomer {pkey!r} in {list(protomer_seqs)}")
                seq = str(protomer_seqs[pkey]).strip().upper()
                unpaired, paired, templates = f">{cid}\n{seq}\n", "", []
            else:
                seq = str(ent["sequence"]).strip().upper()
                msa_key = (str(ent.get("msa_json") or ""), seq)
                if msa_cache is not None and msa_key in msa_cache:
                    unpaired, paired, templates = msa_cache[msa_key]
                elif ent.get("msa_a3m"):
                    unpaired = str(ent["msa_a3m"])
                    paired, templates = "", []
                elif ent.get("msa_json"):
                    unpaired, paired, templates = extract_msa_fields(ent["msa_json"], seq)
                else:
                    unpaired, paired, templates = f">{cid}\n{seq}\n", "", []
            sequences.append(
                {
                    "protein": {
                        "id": cid,
                        "sequence": seq,
                        "unpairedMsa": unpaired,
                        "pairedMsa": paired,
                        "templates": templates,
                    }
                }
            )
        elif etype == "glycan":
            nodes = _nodes_from_glycan_spec(ent)
            anchor_chain = str(ent.get("anchor_chain", "A"))
            anchor_res = int(ent["anchor_res_1based"])
            cids = _next_available_chain_ids(used_chains, len(nodes))
            chain_map = {node.node_id: cids[idx] for idx, node in enumerate(nodes)}
            for node in nodes:
                sequences.append(
                    {"ligand": {"id": chain_map[node.node_id], "ccdCodes": [node.ccd]}}
                )
            for node in nodes:
                child_cid = chain_map[node.node_id]
                if node.parent_id == "ASN":
                    p_ref: list[Any] = [anchor_chain, anchor_res, node.parent_atom]
                else:
                    p_ref = [chain_map[node.parent_id], 1, node.parent_atom]
                bonded_pairs.append([p_ref, [child_cid, 1, node.child_atom]])
        elif etype == "ligand":
            cid = str(ent.get("id") or _next_available_chain_ids(used_chains, 1)[0])
            used_chains.add(cid)
            lig: dict[str, Any] = {"id": cid}
            if ent.get("ccdCodes"):
                lig["ccdCodes"] = list(ent["ccdCodes"])
            if ent.get("smiles"):
                lig["smiles"] = str(ent["smiles"])
            sequences.append({"ligand": lig})
        else:
            raise ValueError(f"Unsupported entity type {etype!r}")

    for pair in state_spec.get("bonded_atom_pairs") or []:
        bonded_pairs.append([list(pair[0]), list(pair[1])])

    payload: dict[str, Any] = {
        "name": str(name),
        "modelSeeds": [int(seed)],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": sequences,
    }
    if bonded_pairs:
        payload["bondedAtomPairs"] = bonded_pairs
    return payload


def build_af3_glyco_json(
    name: str,
    target_seq: str,
    target_n624_1based: int,
    glycoform: str | None,
    binder_seq: str,
    target_msa_fields: tuple[str, str, list[Any]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Convenience builder for 2-chain (target A + binder B) with optional covalent glycan tree."""
    t_seq = target_seq.strip().upper()
    if not (1 <= target_n624_1based <= len(t_seq)):
        raise ValueError(f"target_n624_1based={target_n624_1based} out of range 1..{len(t_seq)}")
    if glycoform is not None and t_seq[target_n624_1based - 1] != "N":
        raise ValueError(
            f"target_seq[{target_n624_1based}]={t_seq[target_n624_1based - 1]!r}, expected 'N'"
        )
    chains: list[dict[str, Any]] = [
        {"type": "protein", "id": "A", "mutable": False, "sequence": t_seq},
        {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
    ]
    if glycoform is not None:
        chains.append(
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": int(target_n624_1based),
                "glycoform": glycoform,
            }
        )
    msa_cache = {("", t_seq): target_msa_fields} if target_msa_fields is not None else None
    return build_state_af3_json(
        name=name,
        state_spec={"name": "glyco" if glycoform else "bare", "chains": chains},
        protomer_seqs={"B": binder_seq},
        msa_cache=msa_cache,
        seed=seed,
    )


# ---------------- AF3 v3.0.1 Hot-JAX & Subprocess Runners ----------------
def _read_af3_outputs(
    out_dir: Path, job_name: str
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Locate and parse AF3 v3.0.1 output CIF, summary_confidences, and confidences JSON."""
    safe_name = job_name.lower()
    candidates = [job_name, safe_name]
    for prefix in candidates:
        for base in (out_dir, out_dir / prefix):
            cif = base / f"{prefix}_model.cif"
            sum_p = base / f"{prefix}_summary_confidences.json"
            conf_p = base / f"{prefix}_confidences.json"
            if cif.exists() and sum_p.exists() and conf_p.exists():
                return (
                    cif,
                    json.loads(sum_p.read_text(encoding="utf-8")),
                    json.loads(conf_p.read_text(encoding="utf-8")),
                )
    raise FileNotFoundError(f"AF3 outputs not found in {out_dir} for job {job_name!r}")


def _call_featurise_input(
    featurise_fn: Any,
    *,
    fold_input: Any,
    buckets: Sequence[int] | None,
    ccd: Any,
    verbose: bool = False,
    ref_max_modified_date: datetime.date | None = datetime.date(2021, 9, 30),
    resolve_msa_overlaps: bool = False,
) -> Any:
    """Call `alphafold3.data.featurisation.featurise_input` across v3.0.1 and post-v3.0.1 APIs.

    `alphafold3` v3.0.1 accepts `(fold_input, ccd, buckets, max_template_date, conformer_max_iterations, verbose)`
    while post-v3.0.1 (e.g. `work` / `main`) renames `max_template_date -> ref_max_modified_date` and adds
    `resolve_msa_overlaps`. Inspecting the callable signature keeps `work` 100% identical while avoiding
    `TypeError` on official `v3.0.1`.
    """
    sig = inspect.signature(featurise_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {
        "fold_input": fold_input,
        "buckets": buckets,
        "ccd": ccd,
        "verbose": verbose,
    }
    if has_var_kw or "ref_max_modified_date" in params:
        kwargs["ref_max_modified_date"] = ref_max_modified_date
    elif "max_template_date" in params:
        kwargs["max_template_date"] = ref_max_modified_date
    if has_var_kw or "resolve_msa_overlaps" in params:
        kwargs["resolve_msa_overlaps"] = resolve_msa_overlaps
    return featurise_fn(**kwargs)


class AF3HotRunner:
    """Persistent in-memory JAX ModelRunner around /opt/soft/alphafold3 (v3.0.1).

    Loads model parameters, Haiku-jitted ModelRunner, and CCD once at init, keeping XLA
    executables hot across all MCMC steps and states without restarting Python.
    """

    def __init__(
        self,
        af3_dir: str | Path = "/opt/soft/alphafold3",
        model_dir: str | Path = "/opt/soft/alphafold3/models",
        jax_cache_dir: str | Path = "<DATA_ROOT>/tmp/jax_cache_af3",
        num_recycles: int = 3,
        num_diffusion_samples: int = 1,
        flash_attention: str = "triton",
        buckets: Sequence[int] = (256, 384, 512, 768, 1024, 1536, 2048),
        gpu_device: int = 0,
    ) -> None:
        os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        py_bin = str(Path(sys.executable).parent)
        if py_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{py_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        import importlib.util

        af3_root = Path(af3_dir)
        if importlib.util.find_spec("alphafold3") is None and af3_root.exists():
            if str(af3_root) not in sys.path:
                sys.path.append(str(af3_root))

        from alphafold3.common import folding_input  # type: ignore[import-not-found]
        from alphafold3.constants import chemical_components  # type: ignore[import-not-found]
        from alphafold3.data import featurisation  # type: ignore[import-not-found]
        from alphafold3.model import model as af3_model  # type: ignore[import-not-found]
        from alphafold3.model import params as af3_params  # type: ignore[import-not-found]
        from alphafold3.model import post_processing  # type: ignore[import-not-found]
        from alphafold3.model.components import utils  # type: ignore[import-not-found]
        import haiku as hk  # type: ignore[import-not-found]
        import jax  # type: ignore[import-not-found]
        from jax import numpy as jnp  # type: ignore[import-not-found]

        Path(jax_cache_dir).mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(jax_cache_dir))

        self._folding_input = folding_input
        self._featurisation = featurisation
        self._post_processing = post_processing
        self._jax = jax
        self._buckets = tuple(int(b) for b in buckets)
        self._ccd = chemical_components.Ccd()

        cfg = af3_model.Model.Config()
        cfg.global_config.flash_attention_implementation = flash_attention
        cfg.heads.diffusion.eval.num_samples = int(num_diffusion_samples)
        cfg.num_recycles = int(num_recycles)
        cfg.return_embeddings = False
        cfg.return_distogram = False

        devices = jax.local_devices(backend="gpu")
        if not devices:
            devices = jax.local_devices()
        device = devices[int(gpu_device)]
        model_params = af3_params.get_model_haiku_params(model_dir=pathlib.Path(model_dir))

        @hk.transform
        def forward_fn(batch: Any) -> Any:
            return af3_model.Model(cfg)(batch)

        jitted_apply = functools.partial(jax.jit(forward_fn.apply, device=device), model_params)
        self._device = device
        self._model_params = model_params
        self._jitted_apply = jitted_apply
        self._af3_model = af3_model
        self._utils = utils
        self._jnp = jnp

    def predict_json(
        self, payload: dict[str, Any], out_dir: Path, job_name: str
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        fold_input = self._folding_input.Input.from_json(json.dumps(payload))
        ccd = self._ccd
        if getattr(fold_input, "user_ccd", None):
            from alphafold3.constants import chemical_components  # type: ignore[import-not-found]

            ccd = chemical_components.Ccd(user_ccd=fold_input.user_ccd)

        examples = _call_featurise_input(
            self._featurisation.featurise_input,
            fold_input=fold_input,
            buckets=self._buckets,
            ccd=ccd,
            verbose=False,
            ref_max_modified_date=datetime.date(2021, 9, 30),
            resolve_msa_overlaps=False,
        )
        best_ir = None
        best_score: float | None = None
        identifier = self._model_params["__meta__"]["__identifier__"].tobytes()

        for seed, example in zip(fold_input.rng_seeds, examples):
            dev_example = self._jax.device_put(
                self._jax.tree_util.tree_map(
                    self._jnp.asarray, self._utils.remove_invalidly_typed_feats(example)
                ),
                self._device,
            )
            raw_res = self._jitted_apply(self._jax.random.PRNGKey(int(seed)), dev_example)
            res = self._jax.tree.map(
                lambda x: np.asarray(
                    x.astype(self._jnp.float32) if getattr(x, "dtype", None) == self._jnp.bfloat16 else x
                ),
                raw_res,
            )
            res_dict = dict(res)
            res_dict["__identifier__"] = identifier
            inf_results = list(
                self._af3_model.Model.get_inference_result(
                    batch=example, result=res_dict, target_name=fold_input.name
                )
            )
            for ir in inf_results:
                score = float(ir.metadata["ranking_score"])
                if best_score is None or score > best_score:
                    best_score = score
                    best_ir = ir

        if best_ir is None:
            raise RuntimeError(f"AF3 returned 0 inference results for {job_name}")

        self._post_processing.write_output(
            inference_result=best_ir,
            output_dir=str(out_dir),
            name=job_name,
        )
        return _read_af3_outputs(out_dir, job_name)


class AF3SubprocessRunner:
    """Clean subprocess fallback calling /opt/soft/alphafold3/run_alphafold.py --norun_data_pipeline."""

    def __init__(
        self,
        af3_dir: str | Path = "/opt/soft/alphafold3",
        model_dir: str | Path = "/opt/soft/alphafold3/models",
        db_dir: str | Path = "/opt/soft/alphafold3/public_databases",
        jax_cache_dir: str | Path = "<DATA_ROOT>/tmp/jax_cache_af3",
        num_recycles: int = 3,
        num_diffusion_samples: int = 1,
        flash_attention: str = "triton",
        python_bin: str = sys.executable,
        tmp_root: str | Path = "<DATA_ROOT>/tmp",
    ) -> None:
        self.af3_dir = Path(af3_dir)
        self.model_dir = Path(model_dir)
        self.db_dir = Path(db_dir)
        self.jax_cache_dir = Path(jax_cache_dir)
        self.num_recycles = int(num_recycles)
        self.num_diffusion_samples = int(num_diffusion_samples)
        self.flash_attention = flash_attention
        self.python_bin = python_bin
        self.tmp_root = Path(tmp_root)

    def predict_json(
        self, payload: dict[str, Any], out_dir: Path, job_name: str
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.jax_cache_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{job_name}_input.json"
        json_path.write_text(json.dumps(payload), encoding="utf-8")

        env = os.environ.copy()
        env.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
        env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        env["TMPDIR"] = str(self.tmp_root)

        cmd = [
            self.python_bin,
            str(self.af3_dir / "run_alphafold.py"),
            f"--json_path={json_path}",
            f"--output_dir={out_dir}",
            f"--model_dir={self.model_dir}",
            f"--db_dir={self.db_dir}",
            f"--jax_compilation_cache_dir={self.jax_cache_dir}",
            "--norun_data_pipeline",
            "--resolve_msa_overlaps=false",
            "--force_output_dir=true",
            f"--num_recycles={self.num_recycles}",
            f"--num_diffusion_samples={self.num_diffusion_samples}",
            f"--flash_attention_implementation={self.flash_attention}",
        ]
        subprocess.run(cmd, check=True, env=env, capture_output=True, text=True)
        return _read_af3_outputs(out_dir, job_name)


class AF3Predictor:
    """Persistent multistate AF3 predictor caching fixed target MSAs once in memory."""

    def __init__(
        self,
        state_specs: Sequence[Mapping[str, Any]],
        cfg: Mapping[str, Any],
        runner: AF3RunnerProtocol | None = None,
        relaxer: Any | None = None,
    ) -> None:
        self.state_specs = list(state_specs)
        self.cfg = dict(cfg)
        # Optional FastRelax of every predicted state before scoring (cfg fastrelax / CLI --fastrelax); tests inject `relaxer`.
        if relaxer is None and bool(cfg.get("fastrelax", False)):
            from .relax import TmolRelaxer

            relaxer = TmolRelaxer.from_config(cfg)
        self.relaxer = relaxer
        self.exclude_aa = str(cfg.get("exclude_aa", "CP"))
        self.forbid_sequon = bool(cfg.get("forbid_sequon", True))
        self.allow_init_forbidden = bool(cfg.get("allow_init_forbidden", False))

        # Pre-load and crop every fixed protein MSA ONCE at startup
        self._msa_cache: dict[tuple[str, str], tuple[str, str, list[Any]]] = {}
        for spec in self.state_specs:
            for ent in spec.get("chains") or []:
                if ent.get("type", "protein") == "protein" and not ent.get("mutable"):
                    seq = str(ent["sequence"]).strip().upper()
                    msa_path = str(ent.get("msa_json") or cfg.get("target_msa_json") or "")
                    key = (msa_path, seq)
                    if key not in self._msa_cache:
                        self._msa_cache[key] = extract_msa_fields(msa_path or None, seq)

        if runner is not None:
            self._runner = runner
        else:
            backend = str(cfg.get("backend", "in_memory")).lower()
            if backend == "subprocess":
                self._runner = AF3SubprocessRunner(
                    af3_dir=cfg.get("af3_dir", "/opt/soft/alphafold3"),
                    model_dir=cfg.get("model_dir", "/opt/soft/alphafold3/models"),
                    db_dir=cfg.get("db_dir", "/opt/soft/alphafold3/public_databases"),
                    jax_cache_dir=cfg.get("jax_cache_dir", "<DATA_ROOT>/tmp/jax_cache_af3"),
                    num_recycles=int(cfg.get("num_recycles", 3)),
                    num_diffusion_samples=int(cfg.get("num_diffusion_samples", 1)),
                    flash_attention=str(cfg.get("flash_attention", "triton")),
                    tmp_root=cfg.get("tmp_root", "<DATA_ROOT>/tmp"),
                )
            else:
                self._runner = AF3HotRunner(
                    af3_dir=cfg.get("af3_dir", "/opt/soft/alphafold3"),
                    model_dir=cfg.get("model_dir", "/opt/soft/alphafold3/models"),
                    jax_cache_dir=cfg.get("jax_cache_dir", "<DATA_ROOT>/tmp/jax_cache_af3"),
                    num_recycles=int(cfg.get("num_recycles", 3)),
                    num_diffusion_samples=int(cfg.get("num_diffusion_samples", 1)),
                    flash_attention=str(cfg.get("flash_attention", "triton")),
                    buckets=cfg.get("buckets", (256, 384, 512, 768, 1024, 1536, 2048)),
                )

    def predict_state(
        self,
        state_spec: Mapping[str, Any],
        protomer_seqs: Mapping[str, str],
        seed: int,
        work_dir: Path,
        tag: str,
    ) -> AF3Prediction:
        """Predict one AF3 state in-memory (validating mutable sequences before folding)."""
        ex_aa = "" if self.allow_init_forbidden else self.exclude_aa
        fb_seq = False if self.allow_init_forbidden else self.forbid_sequon
        for pkey, seq in protomer_seqs.items():
            validate_binder_seq(
                seq,
                f"protomer {pkey}",
                exclude_aa=ex_aa,
                forbid_sequon=fb_seq,
            )

        sname = str(state_spec["name"])
        job_name = f"{tag}_{sname}".lower()
        payload = build_state_af3_json(
            name=job_name,
            state_spec=state_spec,
            protomer_seqs=protomer_seqs,
            msa_cache=self._msa_cache,
            seed=seed,
        )
        t0 = time.time()
        cif_path, summary, conf = self._runner.predict_json(payload, work_dir / sname, job_name)
        wall_s = time.time() - t0

        chain_specs = state_spec.get("chains") or []
        prot_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein"] or ["A"]
        mut_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and c.get("mutable")]
        fixed_chains = [c["id"] for c in chain_specs if c.get("type", "protein") == "protein" and not c.get("mutable")]
        binder_cid = mut_chains[0] if mut_chains else prot_chains[-1]
        other_prots = [c for c in prot_chains if c != binder_cid]
        target_cid = fixed_chains[0] if fixed_chains else (other_prots[0] if other_prots else binder_cid)
        glycan_cids = state_glycan_chain_ids(state_spec)

        relax_meta: dict[str, Any] | None = None
        if self.relaxer is not None:
            raw_cif = Path(cif_path)
            relaxed_cif = raw_cif.with_name(raw_cif.stem + "_relaxed.cif")
            relax_meta = self.relaxer.relax(raw_cif, relaxed_cif, focus_chains=mut_chains or [binder_cid])
            if relax_meta.get("ok"):
                cif_path = relaxed_cif  # downstream scoring / proposals / saved CIFs all use the relaxed structure
            (relaxed_cif.with_suffix(".relax.json")).write_text(json.dumps(relax_meta))

        cx = load_structure(
            cif_path,
            target_chain=target_cid,
            binder_chain=binder_cid,
            glycan_chain_ids=glycan_cids,
        )
        pae = np.asarray(conf["pae"], dtype=np.float64)
        token_chains = list(conf.get("token_chain_ids") or [])
        if not token_chains:
            for cid in prot_chains:
                if cid in cx.all_chains:
                    token_chains.extend([cid] * cx.all_chains[cid].n_res)
            for cid in glycan_cids:
                if cid in cx.glycan_chains:
                    token_chains.extend([cid] * len(cx.glycan_chains[cid].xyz))
        tok_coords = extract_token_coords(cx, token_chains, protein_chains=prot_chains)
        mut_idx = prot_chains.index(binder_cid) if binder_cid in prot_chains else 0
        iptm_val = extract_binder_iptm(summary, chain_idx=mut_idx)

        return AF3Prediction(
            state_name=sname,
            cif_path=Path(cif_path),
            summary=summary,
            confidences=conf,
            complex_coords=cx,
            pae=pae,
            token_chain_ids=token_chains,
            token_coords=tok_coords,
            iptm_binder=iptm_val,
            wall_s=wall_s,
            relax=relax_meta,
        )

    def predict_all(
        self,
        protomer_seqs: Mapping[str, str],
        seed: int,
        work_dir: Path,
        tag: str,
    ) -> dict[str, AF3Prediction]:
        """Predict all configured states for `protomer_seqs` in one persistent session."""
        return {
            str(spec["name"]): self.predict_state(spec, protomer_seqs, seed=seed, work_dir=work_dir, tag=tag)
            for spec in self.state_specs
        }
