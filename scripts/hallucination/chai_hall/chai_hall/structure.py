"""Minimal structure container (heavy atoms only) read from Chai-1 mmCIF/PDB output with gemmi (or pure-Python fallback),
supporting carbohydrate HETATM preservation (NAG, BMA, MAN, FUC, GAL) and general N-chain complexes."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shlex
from typing import Iterable, Sequence

import numpy as np

try:
    import gemmi
except ImportError:  # pragma: no cover - pure-Python fallback used when gemmi is absent
    gemmi = None

BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})
SUGAR_RESNAMES = frozenset({"NAG", "BMA", "MAN", "FUC", "GAL"})


def _infer_element(atom_name: str, elem: str = "") -> str:
    e = elem.strip().upper()
    if e and e not in ("?", "."):
        return e
    an = atom_name.strip().upper()
    if not an:
        return "C"
    if an[0].isdigit() and len(an) > 1:
        return an[1]
    return an[0]


@dataclass
class ChainData:
    resnames: list  # 3-letter names, in chain order
    atom_names: list  # per atom
    xyz: np.ndarray  # [n_atoms, 3]
    atom_res: np.ndarray  # [n_atoms] residue index (0-based)
    elements: list | None = None
    res_ids: list | None = None
    het_flags: list | None = None

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, dtype=float).reshape((-1, 3)) if len(self.xyz) else np.zeros((0, 3), dtype=float)
        self.atom_res = np.asarray(self.atom_res, dtype=int)
        self._idx = [np.where(self.atom_res == i)[0] for i in range(len(self.resnames))]
        if self.elements is None:
            self.elements = [_infer_element(an) for an in self.atom_names]
        if self.res_ids is None:
            self.res_ids = list(range(1, len(self.resnames) + 1))
        if self.het_flags is None:
            self.het_flags = ["H" if r in SUGAR_RESNAMES else "A" for r in self.resnames]

    @property
    def n_res(self):
        return len(self.resnames)

    def _atom(self, i, name):
        for k in self._idx[i]:
            if self.atom_names[k] == name:
                return self.xyz[k]
        return None

    def cb(self):
        """CB per residue (CA for Gly / missing CB), [n_res, 3]."""
        coords = []
        for i in range(self.n_res):
            c = self._atom(i, "CB")
            if c is None:
                c = self._atom(i, "CA")
            if c is None and len(self._idx[i]):
                c = self.xyz[self._idx[i]].mean(0)
            coords.append(c)
        return np.array(coords, dtype=float) if coords else np.zeros((0, 3), dtype=float)

    def ca(self):
        coords = []
        for i in range(self.n_res):
            c = self._atom(i, "CA")
            if c is None and len(self._idx[i]):
                c = self.xyz[self._idx[i]].mean(0)
            coords.append(c)
        return np.array(coords, dtype=float) if coords else np.zeros((0, 3), dtype=float)

    def sidechain_xyz(self, i):
        sel = [k for k in self._idx[i] if self.atom_names[k] not in BACKBONE]
        return self.xyz[sel]

    def atom_records(self, chain_id: str = "A") -> list[dict]:
        """Return lightweight atom dicts compatible with n624_glyco_bench._iter_atoms()."""
        out = []
        for k in range(len(self.atom_names)):
            ri = int(self.atom_res[k])
            out.append({
                "chain_id": chain_id,
                "res_id": int(self.res_ids[ri]),
                "res_name": self.resnames[ri],
                "atom_name": self.atom_names[k],
                "element": self.elements[k],
                "hetero": bool(self.het_flags[ri] == "H"),
                "coord": (float(self.xyz[k, 0]), float(self.xyz[k, 1]), float(self.xyz[k, 2])),
            })
        return out


@dataclass
class Complex:
    target: ChainData
    binder: ChainData
    glycan: ChainData | None = None
    chains: dict[str, ChainData] = field(default_factory=dict)


@dataclass
class StateStructure:
    """General N-chain container preserving protein and glycan chains."""

    chains: dict[str, ChainData]
    chain_order: list[str]

    @property
    def target(self) -> ChainData | None:
        return self.chains.get("A") or (self.chains[self.chain_order[0]] if self.chain_order else None)

    @property
    def binder(self) -> ChainData | None:
        if "B" in self.chains:
            return self.chains["B"]
        return self.chains[self.chain_order[1]] if len(self.chain_order) >= 2 else None

    @property
    def glycan(self) -> ChainData | None:
        """Merge all carbohydrate residues (from chain 'C+' or glycan HETATMs across chains) into one ChainData."""
        resnames, names, xyz, ridx, elems, rids, hflags = [], [], [], [], [], [], []
        for cid in self.chain_order:
            cd = self.chains[cid]
            for ri, rname in enumerate(cd.resnames):
                if rname in SUGAR_RESNAMES:
                    resnames.append(rname)
                    rids.append(cd.res_ids[ri])
                    hflags.append("H")
                    for k in cd._idx[ri]:
                        names.append(cd.atom_names[k])
                        xyz.append(cd.xyz[k])
                        ridx.append(len(resnames) - 1)
                        elems.append(cd.elements[k])
        if not resnames:
            return None
        return ChainData(resnames, names, np.array(xyz, dtype=float), np.array(ridx, dtype=int), elems, rids, hflags)

    def as_complex(self, target_chain: str = "A", binder_chain: str = "B") -> Complex:
        return Complex(
            target=self.chains[target_chain],
            binder=self.chains[binder_chain],
            glycan=self.glycan,
            chains=dict(self.chains),
        )


def _allowed_het(keep_glycans: bool) -> frozenset[str]:
    return frozenset({"MSE"}) | (SUGAR_RESNAMES if keep_glycans else frozenset())


def _chain_data(chain, keep_glycans: bool = False) -> ChainData:
    allowed_het = _allowed_het(keep_glycans)
    resnames, names, xyz, ridx, elems, rids, hflags = [], [], [], [], [], [], []
    for r in chain:
        if r.het_flag == "H" and r.name not in allowed_het:
            continue
        resnames.append(r.name)
        rids.append(int(r.seqid.num) if hasattr(r, "seqid") else len(resnames))
        hflags.append("H" if r.het_flag == "H" else "A")
        for a in r:
            el = a.element.name.upper() if hasattr(a, "element") else _infer_element(a.name)
            if el in ("H", "D"):
                continue
            names.append(a.name)
            xyz.append([a.pos.x, a.pos.y, a.pos.z])
            ridx.append(len(resnames) - 1)
            elems.append(el)
    return ChainData(resnames, names, np.array(xyz, dtype=float), np.array(ridx, dtype=int), elems, rids, hflags)


def _split_cif_tokens(line: str) -> list[str]:
    return shlex.split(line)


def _parse_cif_chains_pure(path: str | Path, keep_glycans: bool = False) -> tuple[dict[str, ChainData], list[str]]:
    """Pure-Python mmCIF _atom_site parser fallback when gemmi is unavailable."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    cols: list[str] = []
    rows: list[list[str]] = []
    in_atom_loop = False
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln == "loop_":
            cols = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("_atom_site."):
                cols.append(lines[j].strip().split(".", 1)[1])
                j += 1
            if cols:
                in_atom_loop = True
                i = j
                continue
        elif in_atom_loop:
            if not ln or ln.startswith("#") or ln == "loop_" or ln.startswith("_") or ln.startswith("data_"):
                in_atom_loop = False
                if rows:
                    break
            else:
                toks = _split_cif_tokens(ln)
                while len(toks) < len(cols) and i + 1 < len(lines):
                    i += 1
                    toks.extend(_split_cif_tokens(lines[i].strip()))
                rows.append(toks[: len(cols)])
        i += 1

    col_idx = {c: k for k, c in enumerate(cols)}
    if not rows or "Cartn_x" not in col_idx:
        raise ValueError(f"No _atom_site coordinate records found in mmCIF: {path}")

    def _get(toks: list[str], *names: str, default: str = "") -> str:
        for nm in names:
            idx = col_idx.get(nm)
            if idx is not None and idx < len(toks):
                v = toks[idx]
                if v not in (".", "?"):
                    return v
        return default

    allowed_het = _allowed_het(keep_glycans)
    first_model: str | None = None
    grouped: dict[str, dict[tuple[str, str, str], dict]] = {}
    chain_order: list[str] = []

    for toks in rows:
        model_id = _get(toks, "pdbx_PDB_model_num", default="1")
        if first_model is None:
            first_model = model_id
        elif model_id != first_model:
            continue
        group_pdb = _get(toks, "group_PDB", default="ATOM").upper()
        resname = _get(toks, "auth_comp_id", "label_comp_id")
        is_het = group_pdb == "HETATM" or resname in SUGAR_RESNAMES
        if is_het and resname not in allowed_het:
            continue
        aname = _get(toks, "auth_atom_id", "label_atom_id")
        elem = _infer_element(aname, _get(toks, "type_symbol"))
        if elem in ("H", "D"):
            continue
        cid = _get(toks, "auth_asym_id", "label_asym_id", default="A")
        seq_str = _get(toks, "auth_seq_id", "label_seq_id", default="1")
        ins = _get(toks, "pdbx_PDB_ins_code", default="")
        if cid not in grouped:
            grouped[cid] = {}
            chain_order.append(cid)
        rkey = (seq_str, ins, resname)
        if rkey not in grouped[cid]:
            try:
                rid = int(seq_str)
            except ValueError:
                rid = len(grouped[cid]) + 1
            grouped[cid][rkey] = {
                "resname": resname,
                "res_id": rid,
                "het_flag": "H" if is_het else "A",
                "atoms": [],
            }
        x = float(_get(toks, "Cartn_x", default="0"))
        y = float(_get(toks, "Cartn_y", default="0"))
        z = float(_get(toks, "Cartn_z", default="0"))
        grouped[cid][rkey]["atoms"].append((aname, elem, [x, y, z]))

    out: dict[str, ChainData] = {}
    for cid in chain_order:
        resnames, names, xyz, ridx, elems, rids, hflags = [], [], [], [], [], [], []
        for rinfo in grouped[cid].values():
            resnames.append(rinfo["resname"])
            rids.append(rinfo["res_id"])
            hflags.append(rinfo["het_flag"])
            ri = len(resnames) - 1
            for aname, elem, coord in rinfo["atoms"]:
                names.append(aname)
                elems.append(elem)
                xyz.append(coord)
                ridx.append(ri)
        out[cid] = ChainData(resnames, names, np.array(xyz, dtype=float), np.array(ridx, dtype=int), elems, rids, hflags)
    return out, chain_order


def _parse_pdb_chains_pure(path: str | Path, keep_glycans: bool = False) -> tuple[dict[str, ChainData], list[str]]:
    """Pure-Python PDB ATOM/HETATM parser fallback when gemmi is unavailable."""
    allowed_het = _allowed_het(keep_glycans)
    grouped: dict[str, dict[tuple[str, str], dict]] = {}
    chain_order: list[str] = []
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("ENDMDL"):
            break
        if not (raw.startswith("ATOM  ") or raw.startswith("HETATM")):
            continue
        is_het = raw.startswith("HETATM")
        resname = raw[17:20].strip()
        if is_het and resname not in allowed_het:
            continue
        aname = raw[12:16].strip()
        elem = _infer_element(aname, raw[76:78] if len(raw) >= 78 else "")
        if elem in ("H", "D"):
            continue
        cid = raw[21].strip() or "A"
        resseq = raw[22:27].strip()
        if cid not in grouped:
            grouped[cid] = {}
            chain_order.append(cid)
        rkey = (resseq, resname)
        if rkey not in grouped[cid]:
            try:
                rid = int(raw[22:26].strip())
            except ValueError:
                rid = len(grouped[cid]) + 1
            grouped[cid][rkey] = {
                "resname": resname,
                "res_id": rid,
                "het_flag": "H" if is_het else "A",
                "atoms": [],
            }
        x, y, z = float(raw[30:38]), float(raw[38:46]), float(raw[46:54])
        grouped[cid][rkey]["atoms"].append((aname, elem, [x, y, z]))

    out: dict[str, ChainData] = {}
    for cid in chain_order:
        resnames, names, xyz, ridx, elems, rids, hflags = [], [], [], [], [], [], []
        for rinfo in grouped[cid].values():
            resnames.append(rinfo["resname"])
            rids.append(rinfo["res_id"])
            hflags.append(rinfo["het_flag"])
            ri = len(resnames) - 1
            for aname, elem, coord in rinfo["atoms"]:
                names.append(aname)
                elems.append(elem)
                xyz.append(coord)
                ridx.append(ri)
        out[cid] = ChainData(resnames, names, np.array(xyz, dtype=float), np.array(ridx, dtype=int), elems, rids, hflags)
    return out, chain_order


def load_state_structure(
    path: str | Path,
    chain_ids: Sequence[str] | None = None,
    keep_glycans: bool = True,
) -> StateStructure:
    """Load all (or specified) chains from an mmCIF/PDB structure, preserving sugar HETATMs when keep_glycans=True."""
    p = Path(path)
    if gemmi is not None:
        st = gemmi.read_structure(str(p))
        st.setup_entities()
        model = st[0]
        chains: dict[str, ChainData] = {}
        order: list[str] = []
        wanted = set(chain_ids) if chain_ids is not None else None
        for ch in model:
            if wanted is not None and ch.name not in wanted:
                continue
            cd = _chain_data(ch, keep_glycans=keep_glycans)
            if cd.n_res > 0:
                chains[ch.name] = cd
                order.append(ch.name)
        return StateStructure(chains=chains, chain_order=order)

    if p.suffix.lower() in (".pdb", ".ent"):
        chains, order = _parse_pdb_chains_pure(p, keep_glycans=keep_glycans)
    else:
        chains, order = _parse_cif_chains_pure(p, keep_glycans=keep_glycans)
    if chain_ids is not None:
        wanted = set(chain_ids)
        order = [c for c in order if c in wanted]
        chains = {c: chains[c] for c in order}
    return StateStructure(chains=chains, chain_order=order)


def load_complex(path, target_chain="A", binder_chain="B", keep_glycans=False, glycan_chains=None):
    """Load target + binder (and optional glycan HETATM chains when keep_glycans=True)."""
    st = load_state_structure(path, keep_glycans=keep_glycans)
    if target_chain not in st.chains:
        raise KeyError(f"Target chain {target_chain!r} not found in {path} (chains={st.chain_order})")
    if binder_chain not in st.chains:
        raise KeyError(f"Binder chain {binder_chain!r} not found in {path} (chains={st.chain_order})")
    gly = None
    if keep_glycans:
        if glycan_chains is not None:
            sub = StateStructure(
                chains={c: st.chains[c] for c in glycan_chains if c in st.chains},
                chain_order=[c for c in glycan_chains if c in st.chains],
            )
            gly = sub.glycan
        else:
            gly = st.glycan
    return Complex(st.chains[target_chain], st.chains[binder_chain], glycan=gly, chains=st.chains)


def cif_to_pdb(cif_path, pdb_path, keep_glycans=True):
    """Write structure as PDB (chains kept; B-factor column = pLDDT 0-100 as Chai writes it)."""
    if gemmi is not None:
        st = gemmi.read_structure(str(cif_path))
        st.remove_hydrogens()
        st.write_pdb(str(pdb_path))
        return
    st = load_state_structure(cif_path, keep_glycans=keep_glycans)
    lines: list[str] = []
    serial = 1
    for cid in st.chain_order:
        cd = st.chains[cid]
        for k in range(len(cd.atom_names)):
            ri = int(cd.atom_res[k])
            rec = "HETATM" if cd.het_flags[ri] == "H" else "ATOM  "
            aname = cd.atom_names[k]
            an_fmt = f"{aname:<4}" if len(aname) == 4 else f" {aname:<3}"
            rname = cd.resnames[ri][:3]
            rid = int(cd.res_ids[ri])
            x, y, z = cd.xyz[k]
            elem = cd.elements[k][:2]
            lines.append(
                f"{rec}{serial:5d} {an_fmt} {rname:>3} {cid[0]}{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2}"
            )
            serial += 1
        lines.append("TER")
    lines.append("END")
    Path(pdb_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
