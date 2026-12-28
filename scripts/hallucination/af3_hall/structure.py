"""Structure containers, pure-Python mmCIF/PDB parsing, interface masking, H-bond, Rg, and core RMSD utilities."""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import re
import shlex
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BACKBONE_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})
POLAR_ELEMENTS: frozenset[str] = frozenset({"N", "O"})
STANDARD_AA3: frozenset[str] = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "MSE",
})
SUGAR_CCDS: frozenset[str] = frozenset({"NAG", "BMA", "MAN", "FUC", "GAL"})
PYRANOSE_RING_ATOMS: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "O5")
GLYCOSIDIC_ACCEPTOR_ATOMS: frozenset[str] = frozenset({"O2", "O3", "O4", "O6"})
AROMATIC_RING_ATOMS: dict[str, tuple[str, ...]] = {
    "PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
}
EXPECTED_SUGAR_STEREO: dict[str, tuple[str, int]] = {
    "NAG": ("4C1", +1),
    "BMA": ("4C1", +1),
    "GAL": ("4C1", +1),
    "MAN": ("4C1", -1),
    "FUC": ("1C4", +1),
}


@dataclasses.dataclass
class ChainAtoms:
    """Heavy-atom container for a single protein or glycan/ligand chain."""

    chain_id: str
    resnames: list[str]
    resids: list[int]
    atom_names: list[str]
    elements: list[str]
    xyz: np.ndarray  # shape [n_atoms, 3]
    atom_res: np.ndarray  # shape [n_atoms], 0-based index into resnames/resids

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape((-1, 3))
        self.atom_res = np.asarray(self.atom_res, dtype=np.int64).reshape((-1,))
        self._res_atom_indices: list[np.ndarray] = [
            np.where(self.atom_res == i)[0] for i in range(len(self.resnames))
        ]

    @property
    def n_res(self) -> int:
        return len(self.resnames)

    def _atom_coord(self, res_idx: int, atom_name: str) -> np.ndarray | None:
        for idx in self._res_atom_indices[res_idx]:
            if self.atom_names[idx] == atom_name:
                return self.xyz[idx]
        return None

    def ca_coords(self) -> np.ndarray:
        """Return [n_res, 3] CA coordinates (fallback to first heavy atom if CA missing)."""
        coords: list[np.ndarray] = []
        for i in range(self.n_res):
            pt = self._atom_coord(i, "CA")
            if pt is None and len(self._res_atom_indices[i]) > 0:
                pt = self.xyz[self._res_atom_indices[i][0]]
            if pt is not None:
                coords.append(pt)
        return np.asarray(coords, dtype=np.float64).reshape((-1, 3))

    def cb_or_ca_coords(self) -> np.ndarray:
        """Return [n_res, 3] representative token coordinates (CB, or CA for GLY/missing CB)."""
        coords: list[np.ndarray] = []
        for i in range(self.n_res):
            pt = self._atom_coord(i, "CB")
            if pt is None:
                pt = self._atom_coord(i, "CA")
            if pt is None and len(self._res_atom_indices[i]) > 0:
                pt = self.xyz[self._res_atom_indices[i][0]]
            if pt is not None:
                coords.append(pt)
        return np.asarray(coords, dtype=np.float64).reshape((-1, 3))


@dataclasses.dataclass
class ComplexCoords:
    """Multi-chain heavy-atom representation supporting monomers, oligomers, and target+binder+glycan."""

    target: ChainAtoms
    binder: ChainAtoms
    glycan_chains: dict[str, ChainAtoms]
    all_chains: dict[str, ChainAtoms] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.all_chains:
            chains: dict[str, ChainAtoms] = {}
            if self.target.n_res > 0:
                chains[self.target.chain_id] = self.target
            if self.binder.n_res > 0:
                chains[self.binder.chain_id] = self.binder
            chains.update(self.glycan_chains)
            self.all_chains = chains

    @property
    def glycan_xyz(self) -> np.ndarray:
        if not self.glycan_chains:
            return np.zeros((0, 3), dtype=np.float64)
        pts = [c.xyz for c in self.glycan_chains.values() if len(c.xyz) > 0]
        return np.vstack(pts) if pts else np.zeros((0, 3), dtype=np.float64)

    @property
    def glycan_polar_xyz(self) -> np.ndarray:
        pts: list[np.ndarray] = []
        for c in self.glycan_chains.values():
            mask = [i for i, el in enumerate(c.elements) if el in POLAR_ELEMENTS]
            if mask:
                pts.append(c.xyz[mask])
        return np.vstack(pts) if pts else np.zeros((0, 3), dtype=np.float64)


def _split_cif_line(line: str) -> list[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    return shlex.split(line)


def _infer_element(atom_name: str, type_symbol: str) -> str:
    sym = type_symbol.strip().upper()
    if sym and sym not in (".", "?"):
        return sym
    cleaned = "".join(ch for ch in atom_name.strip().upper() if ch.isalpha())
    return cleaned[0] if cleaned else "C"


def _build_chain_atoms(
    chain_id: str,
    records: list[tuple[int, str, str, str, tuple[float, float, float]]],
) -> ChainAtoms:
    resnames: list[str] = []
    resids: list[int] = []
    atom_names: list[str] = []
    elements: list[str] = []
    xyz: list[tuple[float, float, float]] = []
    atom_res: list[int] = []
    seen_res: dict[tuple[int, str], int] = {}

    for rid, rname, aname, el, coord in records:
        key = (rid, rname)
        if key not in seen_res:
            seen_res[key] = len(resnames)
            resnames.append(rname)
            resids.append(rid)
        r_idx = seen_res[key]
        atom_names.append(aname)
        elements.append(el)
        xyz.append(coord)
        atom_res.append(r_idx)

    return ChainAtoms(
        chain_id=chain_id,
        resnames=resnames,
        resids=resids,
        atom_names=atom_names,
        elements=elements,
        xyz=np.asarray(xyz, dtype=np.float64).reshape((-1, 3)),
        atom_res=np.asarray(atom_res, dtype=np.int64),
    )


def _parse_mmcif_records(text: str) -> dict[str, list[tuple[int, str, str, str, tuple[float, float, float]]]]:
    lines = text.splitlines()
    n = len(lines)
    i = 0
    by_chain: dict[str, list[tuple[int, str, str, str, tuple[float, float, float]]]] = {}

    while i < n:
        ln = lines[i].strip()
        if ln == "loop_":
            i += 1
            headers: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            if headers and all(h.startswith("_atom_site.") for h in headers):
                col = {h.split(".", 1)[1]: idx for idx, h in enumerate(headers)}
                idx_group = col.get("group_PDB")
                idx_atom = col.get("label_atom_id", col.get("auth_atom_id"))
                idx_comp = col.get("label_comp_id", col.get("auth_comp_id"))
                idx_asym = col.get("auth_asym_id", col.get("label_asym_id"))
                idx_seq = col.get("auth_seq_id", col.get("label_seq_id"))
                idx_x = col.get("Cartn_x")
                idx_y = col.get("Cartn_y")
                idx_z = col.get("Cartn_z")
                idx_sym = col.get("type_symbol")
                idx_alt = col.get("label_alt_id")
                idx_model = col.get("pdbx_PDB_model_num")
                first_model: str | None = None

                while i < n:
                    raw = lines[i].strip()
                    if not raw or raw.startswith("#"):
                        i += 1
                        continue
                    if raw == "loop_" or raw.startswith("_") or raw.startswith("data_"):
                        break
                    toks = _split_cif_line(raw)
                    i += 1
                    if len(toks) < len(headers):
                        continue
                    if idx_model is not None:
                        mval = toks[idx_model]
                        if first_model is None:
                            first_model = mval
                        elif mval != first_model:
                            continue
                    if idx_alt is not None and toks[idx_alt] not in (".", "?", "A"):
                        continue
                    grp = toks[idx_group] if idx_group is not None else "ATOM"
                    if grp not in ("ATOM", "HETATM"):
                        continue
                    aname = toks[idx_atom]
                    rname = toks[idx_comp]
                    chain = toks[idx_asym]
                    el = _infer_element(aname, toks[idx_sym] if idx_sym is not None else "")
                    if el in ("H", "D"):
                        continue
                    seq_tok = toks[idx_seq] if idx_seq is not None else "1"
                    rid = int(seq_tok) if seq_tok not in (".", "?") else 1
                    coord = (float(toks[idx_x]), float(toks[idx_y]), float(toks[idx_z]))
                    by_chain.setdefault(chain, []).append((rid, rname, aname, el, coord))
                continue
        i += 1
    return by_chain


def _parse_pdb_records(text: str) -> dict[str, list[tuple[int, str, str, str, tuple[float, float, float]]]]:
    by_chain: dict[str, list[tuple[int, str, str, str, tuple[float, float, float]]]] = {}
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        alt = line[16:17].strip()
        if alt not in ("", "A"):
            continue
        aname = line[12:16].strip()
        rname = line[17:20].strip()
        chain = line[21:22].strip() or "A"
        rid_str = line[22:26].strip()
        rid = int(rid_str) if rid_str else 1
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        el = _infer_element(aname, line[76:78] if len(line) >= 78 else "")
        if el in ("H", "D"):
            continue
        by_chain.setdefault(chain, []).append((rid, rname, aname, el, (x, y, z)))
    return by_chain


def load_structure(
    path: str | Path,
    target_chain: str = "A",
    binder_chain: str = "B",
    glycan_chain_ids: Sequence[str] | None = None,
) -> ComplexCoords:
    """Load mmCIF or PDB structure (heavy atoms only) into ComplexCoords."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".cif", ".mmcif") or "_atom_site." in text:
        by_chain = _parse_mmcif_records(text)
    else:
        by_chain = _parse_pdb_records(text)

    empty_chain = lambda cid: ChainAtoms(
        cid, [], [], [], [], np.zeros((0, 3)), np.zeros((0,), dtype=np.int64)
    )
    all_chains = {cid: _build_chain_atoms(cid, recs) for cid, recs in by_chain.items()}
    tgt = all_chains.get(target_chain, empty_chain(target_chain))
    bnd = all_chains.get(binder_chain, empty_chain(binder_chain))
    if glycan_chain_ids is not None:
        g_set = set(glycan_chain_ids)
        glycan_chains = {cid: c_atoms for cid, c_atoms in all_chains.items() if cid in g_set}
    else:
        glycan_chains = {
            cid: c_atoms
            for cid, c_atoms in all_chains.items()
            if cid not in (target_chain, binder_chain)
            and not all(rn in STANDARD_AA3 for rn in c_atoms.resnames)
        }
    return ComplexCoords(target=tgt, binder=bnd, glycan_chains=glycan_chains, all_chains=all_chains)


def cif_to_pdb(cif_path: str | Path, pdb_path: str | Path) -> None:
    """Convert mmCIF to PDB (protein chains) for ProteinMPNN or visualization."""
    try:
        import gemmi

        st = gemmi.read_structure(str(cif_path))
        st.remove_hydrogens()
        st.write_pdb(str(pdb_path))
        return
    except ImportError:
        pass

    cx = load_structure(cif_path)
    lines: list[str] = []
    serial = 1
    for cid in sorted(cx.all_chains):
        chain = cx.all_chains[cid]
        is_het = (cid in cx.glycan_chains) or (
            chain.n_res > 0 and not all(rn in STANDARD_AA3 for rn in chain.resnames)
        )
        rec_kw = "HETATM" if is_het else "ATOM  "
        for idx in range(len(chain.atom_names)):
            r_idx = int(chain.atom_res[idx])
            rname = chain.resnames[r_idx][:3].rjust(3)
            rid = chain.resids[r_idx]
            aname = chain.atom_names[idx]
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
            el = chain.elements[idx][:2].rjust(2)
            x, y, z = chain.xyz[idx]
            lines.append(
                f"{rec_kw}{serial:5d} {aname_fmt} {rname} {chain.chain_id:1s}{rid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el}"
            )
            serial += 1
    lines.append("END")
    Path(pdb_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_interface_mask(
    cx: ComplexCoords,
    interface_dist: float = 6.0,
    explicit_positions: Sequence[int] | None = None,
    mutable_chain: str = "B",
    partner_chains: Sequence[str] | None = None,
) -> list[int]:
    """Return sorted 0-based mutable chain indices within `interface_dist` (Å) of partner/glycan chains,
    or converted from explicit 1-based positions."""
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    n_b = m_chain.n_res
    if explicit_positions:
        pos = sorted({int(p) - 1 for p in explicit_positions})
        bad = [p + 1 for p in pos if not (0 <= p < n_b)]
        if bad:
            raise ValueError(f"explicit_positions out of range 1..{n_b}: {bad}")
        return pos

    if n_b == 0 or len(m_chain.xyz) == 0:
        return []

    if partner_chains is not None:
        ref_pts_list = [
            cx.all_chains[cid].xyz
            for cid in partner_chains
            if cid in cx.all_chains and len(cx.all_chains[cid].xyz) > 0
        ]
    else:
        ref_pts_list = [
            c.xyz for cid, c in cx.all_chains.items() if cid != mutable_chain and len(c.xyz) > 0
        ]
    if not ref_pts_list:
        return []
    ref_pts = np.vstack(ref_pts_list)

    d_mat = np.linalg.norm(m_chain.xyz[:, None, :] - ref_pts[None, :, :], axis=-1)
    atom_min_d = d_mat.min(axis=1)
    mutable: list[int] = []
    for r_idx in range(n_b):
        atom_idx = m_chain._res_atom_indices[r_idx]
        if len(atom_idx) > 0 and float(atom_min_d[atom_idx].min()) <= float(interface_dist):
            mutable.append(r_idx)
    return mutable


def compute_core_positions(seq_len: int, mutable_positions: Sequence[int]) -> list[int]:
    """Return sorted 0-based positions belonging to the frozen fold core."""
    mut_set = set(int(p) for p in mutable_positions)
    return [i for i in range(seq_len) if i not in mut_set]


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (R, mobile_centroid, target_centroid) aligning mobile onto target via Kabsch SVD."""
    mc = mobile.mean(axis=0)
    tc = target.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    det_sign = float(np.sign(np.linalg.det(u @ vt)))
    if det_sign == 0.0:
        det_sign = 1.0
    d_mat = np.diag([1.0, 1.0, det_sign])
    rot = u @ d_mat @ vt
    return rot, mc, tc


def _chain_ca_coords_in_range(
    chain: ChainAtoms,
    res_range: Sequence[int] | None,
) -> np.ndarray:
    """Return CA coordinates for `chain`, optionally restricted to inclusive 1-based `res_range`."""
    if res_range is None:
        return chain.ca_coords()
    lo, hi = int(res_range[0]), int(res_range[1])
    pts: list[np.ndarray] = []
    for r_idx, rid in enumerate(chain.resids):
        if lo <= int(rid) <= hi:
            pt = chain._atom_coord(r_idx, "CA")
            if pt is not None:
                pts.append(pt)
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def compute_core_ca_rmsd(
    pred_cx: ComplexCoords,
    ref_cx: ComplexCoords,
    core_positions: Sequence[int] | None = None,
    mutable_chain: str = "B",
    align_chain: str = "A",
    align_res_range: Sequence[int] | None = None,
) -> float:
    """Superpose `align_chain` CA (optionally scoped to `align_res_range`) onto reference and return core CA RMSD (Å)."""
    p_bnd_chain = pred_cx.all_chains.get(mutable_chain, pred_cx.binder)
    r_bnd_chain = ref_cx.all_chains.get(mutable_chain, ref_cx.binder)
    p_bnd = p_bnd_chain.ca_coords()
    r_bnd = r_bnd_chain.ca_coords()

    if len(p_bnd) == 0 or len(p_bnd) != len(r_bnd):
        return float("nan")

    if core_positions:
        idx = [int(i) for i in core_positions if 0 <= int(i) < len(p_bnd)]
    else:
        idx = list(range(len(p_bnd)))
    if not idx:
        idx = list(range(len(p_bnd)))

    p_tgt_chain = pred_cx.all_chains.get(align_chain, pred_cx.target)
    r_tgt_chain = ref_cx.all_chains.get(align_chain, ref_cx.target)
    p_tgt = _chain_ca_coords_in_range(p_tgt_chain, align_res_range)
    r_tgt = _chain_ca_coords_in_range(r_tgt_chain, align_res_range)

    if align_chain != mutable_chain and len(p_tgt) >= 3 and len(p_tgt) == len(r_tgt):
        rot, mc, tc = kabsch_align(p_tgt, r_tgt)
        aligned_bnd = (p_bnd[idx] - mc) @ rot + tc
    else:
        rot, mc, tc = kabsch_align(p_bnd[idx], r_bnd[idx])
        aligned_bnd = (p_bnd[idx] - mc) @ rot + tc

    sq = np.sum((aligned_bnd - r_bnd[idx]) ** 2, axis=1)
    return float(np.sqrt(np.mean(sq)))


def count_glycan_hbonds(
    cx: ComplexCoords,
    cutoff: float = 3.5,
    mutable_chain: str = "B",
    glycan_chains: Sequence[str] | None = None,
) -> int:
    """Count polar H-bond contacts (mutable chain N/O to glycan N/O heavy atoms <= cutoff Å)."""
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    if glycan_chains is not None:
        g_pts = [
            cx.all_chains[cid].xyz[[i for i, el in enumerate(cx.all_chains[cid].elements) if el in POLAR_ELEMENTS]]
            for cid in glycan_chains
            if cid in cx.all_chains
        ]
        g_pts = [p for p in g_pts if len(p) > 0]
        g_pol = np.vstack(g_pts) if g_pts else np.zeros((0, 3), dtype=np.float64)
    else:
        g_pol = cx.glycan_polar_xyz

    if len(g_pol) == 0 or len(m_chain.xyz) == 0:
        return 0
    b_pol_idx = [i for i, el in enumerate(m_chain.elements) if el in POLAR_ELEMENTS]
    if not b_pol_idx:
        return 0
    b_pol = m_chain.xyz[b_pol_idx]
    d_mat = np.linalg.norm(b_pol[:, None, :] - g_pol[None, :, :], axis=-1)
    return int(np.sum(d_mat <= float(cutoff)))


def count_glycan_contacts(
    cx: ComplexCoords,
    cutoff: float = 4.5,
    mutable_chain: str = "B",
) -> int:
    """Count mutable chain heavy atoms within `cutoff` (Å) of any glycan heavy atom."""
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    g_xyz = cx.glycan_xyz
    if len(g_xyz) == 0 or len(m_chain.xyz) == 0:
        return 0
    d_mat = np.linalg.norm(m_chain.xyz[:, None, :] - g_xyz[None, :, :], axis=-1)
    return int(np.sum(d_mat.min(axis=1) <= float(cutoff)))


def count_nonstem_sugars_hit(
    cx: ComplexCoords,
    cutoff: float = 4.5,
    mutable_chain: str = "B",
    target_chain: str = "A",
    anchor_res_1based: int | None = None,
) -> int:
    """Count contacted non-chitobiose-stem sugar chains within `cutoff` (Å) of `mutable_chain`."""
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    if len(m_chain.xyz) == 0 or not cx.glycan_chains:
        return 0

    nag_cids = sorted(
        cid
        for cid, ch in cx.glycan_chains.items()
        if len(ch.xyz) > 0 and any(rn == "NAG" for rn in ch.resnames)
    )
    stem_cids: set[str] = set()
    if nag_cids:
        t_chain = cx.all_chains.get(target_chain, cx.target)
        nd2_pt: np.ndarray | None = None
        if t_chain.n_res > 0:
            if anchor_res_1based is not None:
                for r_idx, rid in enumerate(t_chain.resids):
                    if rid == int(anchor_res_1based):
                        nd2_pt = t_chain._atom_coord(r_idx, "ND2")
                        if nd2_pt is None:
                            nd2_pt = t_chain._atom_coord(r_idx, "CA")
                        break
            if nd2_pt is None:
                for r_idx, rn in enumerate(t_chain.resnames):
                    if rn == "ASN":
                        nd2_pt = t_chain._atom_coord(r_idx, "ND2")
                        if nd2_pt is not None:
                            break

        def _c1_or_cent(ch: ChainAtoms) -> np.ndarray:
            for r_idx in range(ch.n_res):
                c1 = ch._atom_coord(r_idx, "C1")
                if c1 is not None:
                    return c1
            return ch.xyz.mean(axis=0)

        if nd2_pt is not None:
            r1 = min(nag_cids, key=lambda c: float(np.linalg.norm(_c1_or_cent(cx.glycan_chains[c]) - nd2_pt)))
        else:
            r1 = nag_cids[0]
        stem_cids.add(r1)
        rem_nags = [c for c in nag_cids if c != r1]
        if rem_nags:
            r1_ch = cx.glycan_chains[r1]
            r1_ref = r1_ch._atom_coord(0, "O4") if r1_ch.n_res > 0 else None
            if r1_ref is None:
                r1_ref = r1_ch.xyz.mean(axis=0)
            r2 = min(rem_nags, key=lambda c: float(np.linalg.norm(_c1_or_cent(cx.glycan_chains[c]) - r1_ref)))
            stem_cids.add(r2)

    hit = 0
    cut = float(cutoff)
    for cid, g_chain in cx.glycan_chains.items():
        if cid in stem_cids or len(g_chain.xyz) == 0:
            continue
        d_mat = np.linalg.norm(m_chain.xyz[:, None, :] - g_chain.xyz[None, :, :], axis=-1)
        if float(d_mat.min()) <= cut:
            hit += 1
    return hit


def _ring_centroid_and_normal(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cent = pts.mean(axis=0)
    centered = pts - cent
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    nrm = float(np.linalg.norm(normal))
    if nrm > 1e-12:
        normal = normal / nrm
    return cent, normal


def count_ch_pi_contacts(
    cx: ComplexCoords,
    dist_cutoff: float = 5.0,
    tilt_deg: float = 35.0,
    mutable_chain: str = "B",
    *,
    min_dist: float = 0.0,
    trp_tyr_only: bool = False,
    target_glycan_chains: Sequence[str] | None = None,
    mutable_chains: Sequence[str] | None = None,
) -> int:
    """Count PHE/TYR/TRP (or TRP/TYR when `trp_tyr_only=True`) residues forming CH-pi stacking with a sugar ring."""
    chain_ids = tuple(mutable_chains) if mutable_chains is not None else (mutable_chain,)
    m_chains = [cx.all_chains.get(cid, cx.binder if cid == mutable_chain else None) for cid in chain_ids]
    m_chains = [ch for ch in m_chains if ch is not None and ch.n_res > 0]
    if not m_chains or not cx.glycan_chains:
        return 0

    g_items = (
        [(cid, cx.glycan_chains[cid]) for cid in target_glycan_chains if cid in cx.glycan_chains]
        if target_glycan_chains is not None
        else list(cx.glycan_chains.items())
    )
    sugar_rings: list[tuple[np.ndarray, np.ndarray]] = []
    for _, g_chain in g_items:
        if len(g_chain.xyz) < 3:
            continue
        ring_idx = [i for i, an in enumerate(g_chain.atom_names) if an in PYRANOSE_RING_ATOMS]
        pts = g_chain.xyz[ring_idx] if len(ring_idx) >= 4 else g_chain.xyz
        if len(pts) >= 3:
            sugar_rings.append(_ring_centroid_and_normal(pts))

    if not sugar_rings:
        return 0

    cos_cut = math.cos(math.radians(float(tilt_deg)))
    d_min = float(min_dist)
    d_cut = float(dist_cutoff)
    allowed_res = ("TYR", "TRP") if trp_tyr_only else ("PHE", "TYR", "TRP")
    contacts = 0
    for m_chain in m_chains:
        for r_idx, rname in enumerate(m_chain.resnames):
            if rname not in allowed_res:
                continue
            ring_names = AROMATIC_RING_ATOMS.get(rname)
            if ring_names is None:
                continue
            pts_list: list[np.ndarray] = []
            for an in ring_names:
                pt = m_chain._atom_coord(r_idx, an)
                if pt is not None:
                    pts_list.append(pt)
            if len(pts_list) < 4:
                continue
            acent, anorm = _ring_centroid_and_normal(np.asarray(pts_list, dtype=np.float64))
            if any(
                d_min <= float(np.linalg.norm(acent - scent)) <= d_cut
                and abs(float(np.dot(anorm, snorm))) >= cos_cut
                for scent, snorm in sugar_rings
            ):
                contacts += 1
    return contacts


def count_sushi4_contacts(
    cx: ComplexCoords,
    cutoff: float = 4.5,
    target_chain: str = "A",
    mutable_chain: str = "B",
    res_range: Sequence[int] | None = None,
) -> int:
    """Count distinct residues in `target_chain` (optionally scoped to `res_range`) within `cutoff` (Å) of `mutable_chain`."""
    t_chain = cx.all_chains.get(target_chain, cx.target)
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    if t_chain.n_res == 0 or len(t_chain.xyz) == 0 or len(m_chain.xyz) == 0:
        return 0
    lo, hi = (int(res_range[0]), int(res_range[1])) if res_range is not None else (None, None)
    d_mat = np.linalg.norm(t_chain.xyz[:, None, :] - m_chain.xyz[None, :, :], axis=-1)
    atom_hit = d_mat.min(axis=1) <= float(cutoff)
    cnt = 0
    for r_idx in range(t_chain.n_res):
        if lo is not None and hi is not None:
            rid = int(t_chain.resids[r_idx])
            if not (lo <= rid <= hi):
                continue
        a_idx = t_chain._res_atom_indices[r_idx]
        if len(a_idx) > 0 and bool(atom_hit[a_idx].any()):
            cnt += 1
    return cnt


def count_arm2_ctld_contacts(
    cx: ComplexCoords,
    ctld_res_range: Sequence[int] = (1, 129),
    target_chain: str = "A",
    binder_chain: str = "B",
    cutoff: float = 4.5,
) -> int:
    """Count heavy-atom pairs <= `cutoff` (Å) between `binder_chain` and AF3-native `target_chain` `ctld_res_range`."""
    t_chain = cx.all_chains.get(target_chain, cx.target)
    b_chain = cx.all_chains.get(binder_chain, cx.binder)
    if t_chain.n_res == 0 or len(t_chain.xyz) == 0 or len(b_chain.xyz) == 0:
        return 0
    lo, hi = int(ctld_res_range[0]), int(ctld_res_range[1])
    ctld_idx: list[int] = []
    for r_idx, rid in enumerate(t_chain.resids):
        if lo <= int(rid) <= hi:
            ctld_idx.extend(int(i) for i in t_chain._res_atom_indices[r_idx])
    if not ctld_idx:
        return 0
    ctld_xyz = t_chain.xyz[np.asarray(ctld_idx, dtype=np.int64)]
    d_mat = np.linalg.norm(b_chain.xyz[:, None, :] - ctld_xyz[None, :, :], axis=-1)
    return int(np.sum(d_mat <= float(cutoff)))


def _cremer_pople_pucker(ring_o5_to_c5: np.ndarray) -> tuple[float, float]:
    """Compute Cremer-Pople (Q, theta_deg) for ordered 6-ring atoms (O5, C1, C2, C3, C4, C5)."""
    if ring_o5_to_c5.shape != (6, 3):
        return 0.0, float("nan")
    rel = ring_o5_to_c5 - ring_o5_to_c5.mean(axis=0)
    j = np.arange(6, dtype=np.float64)
    ang = 2.0 * math.pi * j / 6.0
    rp = (rel * np.sin(ang)[:, None]).sum(axis=0)
    rpp = (rel * np.cos(ang)[:, None]).sum(axis=0)
    n_vec = np.cross(rp, rpp)
    n_len = float(np.linalg.norm(n_vec))
    if n_len < 1e-9:
        return 0.0, float("nan")
    z = rel @ (n_vec / n_len)
    ang2 = 4.0 * math.pi * j / 6.0
    q2_cos = math.sqrt(1.0 / 3.0) * float(np.sum(z * np.cos(ang2)))
    q2_sin = -math.sqrt(1.0 / 3.0) * float(np.sum(z * np.sin(ang2)))
    q2 = math.hypot(q2_cos, q2_sin)
    alt = np.where((np.arange(6) % 2) == 0, 1.0, -1.0)
    q3 = math.sqrt(1.0 / 6.0) * float(np.sum(alt * z))
    return float(math.hypot(q2, q3)), float(math.degrees(math.atan2(q2, q3)))


def compute_glycan_rg(
    cx: ComplexCoords,
    target_glycan_chains: Sequence[str] | None = None,
) -> float:
    """Compute heavy-atom radius of gyration (Å) of glycan chains (or selected sub-epitope chains)."""
    if not cx.glycan_chains:
        return 0.0
    pts_list = [
        cx.glycan_chains[cid].xyz
        for cid in (target_glycan_chains if target_glycan_chains is not None else sorted(cx.glycan_chains))
        if cid in cx.glycan_chains and len(cx.glycan_chains[cid].xyz) > 0
    ]
    if not pts_list:
        return 0.0
    pts = np.vstack(pts_list)
    if len(pts) < 2:
        return 0.0
    cent = pts.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((pts - cent) ** 2, axis=1))))


def evaluate_glyco_stereo(
    cx: ComplexCoords,
    anchor_res_1based: int | None = None,
    expected_n_sugars: int | None = None,
    target_chain: str = "A",
    mutable_chain: str = "B",
    *,
    raw_af3_mode: bool = True,
    ref_glycan_rg: float | None = None,
    clash_cutoff: float = 2.20,
    severe_clash_cutoff: float = 1.85,
    min_clash_hard_cutoff: float = 1.50,
    hard_clash_185_min_count: int = 2,
    hard_clash_220_min_count: int = 6,
    max_inter_sugar_bond: float = 2.20,
    min_rg_ratio: float = 0.60,
    contact_anomer_cutoff: float = 4.5,
    core_stem_chains: Sequence[str] = ("C", "D", "F", "G", "H"),
) -> dict[str, Any]:
    """Evaluate glycan stereochemistry (with raw AF3 tolerances) AND two-tier hard-fail hack detectors.

    In `raw_af3_mode=True`, unrelaxed AF3 CIFs are allowed realistic raw covalent tolerances
    (`ND2-C1 <= 3.2 Å`, `CG-ND2-C1 in [80°, 160°]`, inter-sugar bonds in `[1.15, 2.05] Å`, Cremer-Pople
    `Q >= 0.25`, chair `theta` `4C1 <= 55°` / `1C4 >= 125°`, `plane_rmsd >= 0.10` across all sugars),
    and the C1 anomer sign check is scoped to root `R1` + `core_stem_chains` (default `C,D,F,G,H`) +
    binder-contacted sugars (`< contact_anomer_cutoff` Å from binder), logging non-contacted peripheral
    tip flips in `peripheral_anomer_flips`. When `raw_af3_mode=False`, strict post-FastRelax tolerances
    and all-sugar anomer checks are enforced.

    True stereochemical hacks flag `stereo_hard_fail=True`:
      1. Severe binder–sugar heavy-atom clashes (`min_dist < min_clash_hard_cutoff` [1.50 Å], OR
         `n_clash_185 >= hard_clash_185_min_count` [2], OR `n_clash_220 >= hard_clash_220_min_count` [6]),
      2. Broken inter-sugar glycosidic bonds (`> max_inter_sugar_bond`, default 2.20 Å),
      3. Collapsed glycan Rg (`< min_rg_ratio * ref_glycan_rg`, default `0.60 * ref_rg`),
      4. W11-32: C1 anomer chiral inversion on root `R1`, any core-stem sugar (`core_stem_chains`),
         or any binder-contacted sugar (`< contact_anomer_cutoff` Å). Uncontacted peripheral tips
         (`> contact_anomer_cutoff` Å and not in `core_stem_chains`) remain diagnostic-only.
    """
    gly_rg = compute_glycan_rg(cx)
    gly_rg_ratio = (
        float(gly_rg / float(ref_glycan_rg))
        if (ref_glycan_rg is not None and float(ref_glycan_rg) > 1e-6 and gly_rg > 0.0)
        else 1.0
    )

    out: dict[str, Any] = {
        "glyco_stereo_ok": 1,
        "core_contacted_stereo_ok": 1,
        "all_sugars_anomer_ok": 1,
        "stereo_hard_fail": False,
        "stereo_hard_fail_reasons": [],
        "binder_sugar_clash_22a": 0,
        "binder_sugar_clash_185a": 0,
        "min_binder_sugar_dist": 99.9,
        "max_inter_sugar_bond": 0.0,
        "nd2_c1_dist": float("nan"),
        "glycan_rg": float(gly_rg),
        "glycan_rg_ratio": float(gly_rg_ratio),
        "peripheral_anomer_flips": 0,
        "peripheral_anomer_flip_chains": [],
    }

    if not cx.glycan_chains:
        ok_empty = 1 if expected_n_sugars in (None, 0) else 0
        out["glyco_stereo_ok"] = ok_empty
        out["core_contacted_stereo_ok"] = ok_empty
        out["all_sugars_anomer_ok"] = ok_empty
        return out

    # Hard-fail #1 (two-tier): severe binder-sugar heavy-atom clashes vs soft minor contacts
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    g_xyz = cx.glycan_xyz
    if len(m_chain.xyz) > 0 and len(g_xyz) > 0:
        d2 = np.sum((m_chain.xyz[:, None, :] - g_xyz[None, :, :]) ** 2, axis=-1)
        min_d = float(math.sqrt(float(np.min(d2))))
        n_clash_220 = int(np.sum(d2 < float(clash_cutoff) ** 2))
        n_clash_185 = int(np.sum(d2 < float(severe_clash_cutoff) ** 2))
        out["binder_sugar_clash_22a"] = n_clash_220
        out["binder_sugar_clash_185a"] = n_clash_185
        out["min_binder_sugar_dist"] = round(min_d, 4)
        if min_d < float(min_clash_hard_cutoff):
            out["stereo_hard_fail"] = True
            out["stereo_hard_fail_reasons"].append(
                f"binder_sugar_min_dist:{min_d:.2f}A<{min_clash_hard_cutoff:.2f}A"
            )
        if n_clash_185 >= int(hard_clash_185_min_count):
            out["stereo_hard_fail"] = True
            out["stereo_hard_fail_reasons"].append(
                f"binder_sugar_clash<{severe_clash_cutoff:.2f}A:{n_clash_185}>={int(hard_clash_185_min_count)}"
            )
        if n_clash_220 >= int(hard_clash_220_min_count):
            out["stereo_hard_fail"] = True
            out["stereo_hard_fail_reasons"].append(
                f"binder_sugar_clash<{clash_cutoff:.2f}A:{n_clash_220}>={int(hard_clash_220_min_count)}"
            )

    # Hard-fail #3: collapsed glycan Rg (< 0.6 * ref_rg)
    if ref_glycan_rg is not None and float(ref_glycan_rg) > 1e-6 and gly_rg > 0.0:
        if gly_rg < float(min_rg_ratio) * float(ref_glycan_rg):
            out["stereo_hard_fail"] = True
            out["stereo_hard_fail_reasons"].append(
                f"collapsed_glycan_rg:{gly_rg:.2f}<{min_rg_ratio:.2f}*{float(ref_glycan_rg):.2f}"
            )

    if expected_n_sugars is not None and len(cx.glycan_chains) != int(expected_n_sugars):
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0
        out["all_sugars_anomer_ok"] = 0
        return out

    sugars: dict[str, tuple[str, dict[str, np.ndarray]]] = {}
    for cid, g_chain in cx.glycan_chains.items():
        if g_chain.n_res == 0:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
            out["all_sugars_anomer_ok"] = 0
            return out
        ccd = g_chain.resnames[0]
        amap: dict[str, np.ndarray] = {}
        for idx, aname in enumerate(g_chain.atom_names):
            amap[aname] = g_chain.xyz[idx]
        if "O1" in amap:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
            out["all_sugars_anomer_ok"] = 0
            return out
        sugars[cid] = (ccd, amap)

    # Identify root sugar R1 nearest to ASN ND2 (if present), else first sugar with C1
    t_chain = cx.all_chains.get(target_chain, cx.target)
    cg_xyz: np.ndarray | None = None
    nd2_xyz: np.ndarray | None = None
    if t_chain.n_res > 0:
        if anchor_res_1based is not None:
            for r_idx, rid in enumerate(t_chain.resids):
                if rid == int(anchor_res_1based) and t_chain.resnames[r_idx] == "ASN":
                    cg_xyz = t_chain._atom_coord(r_idx, "CG")
                    nd2_xyz = t_chain._atom_coord(r_idx, "ND2")
                    break
        else:
            best_asn_d = float("inf")
            for r_idx, rn in enumerate(t_chain.resnames):
                if rn != "ASN":
                    continue
                cg = t_chain._atom_coord(r_idx, "CG")
                nd2 = t_chain._atom_coord(r_idx, "ND2")
                if cg is None or nd2 is None:
                    continue
                for _, amap in sugars.values():
                    if "C1" in amap:
                        d = float(np.linalg.norm(nd2 - amap["C1"]))
                        if d < best_asn_d:
                            best_asn_d = d
                            cg_xyz, nd2_xyz = cg, nd2

    r1_cid: str | None = None
    r1_nd2_c1 = float("inf")
    if nd2_xyz is not None:
        for cid, (_, amap) in sugars.items():
            if "C1" in amap:
                d = float(np.linalg.norm(nd2_xyz - amap["C1"]))
                if d < r1_nd2_c1:
                    r1_nd2_c1 = d
                    r1_cid = cid
    else:
        for cid, (_, amap) in sugars.items():
            if "C1" in amap:
                r1_cid = cid
                break

    # Inter-sugar glycosidic bonds (computed even if ND2 is missing so broken bonds ALWAYS trigger hard-fail #2)
    inter_bonds: list[float] = []
    partner_xyz: dict[str, np.ndarray] = {}
    if r1_cid is not None and nd2_xyz is not None:
        partner_xyz[r1_cid] = nd2_xyz
        out["nd2_c1_dist"] = float(r1_nd2_c1)

    has_any_acceptor = any(
        any(oname in o_amap for oname in GLYCOSIDIC_ACCEPTOR_ATOMS)
        for _, o_amap in sugars.values()
    )
    missing_inter_bond = False
    if r1_cid is not None and len(sugars) >= 2 and has_any_acceptor:
        for cid, (_, amap) in sugars.items():
            if cid == r1_cid:
                continue
            if "C1" not in amap:
                missing_inter_bond = True
                continue
            c1_xyz = amap["C1"]
            best_d = float("inf")
            best_o: np.ndarray | None = None
            for o_cid, (_, o_amap) in sugars.items():
                if o_cid == cid:
                    continue
                for oname in GLYCOSIDIC_ACCEPTOR_ATOMS:
                    if oname in o_amap:
                        d = float(np.linalg.norm(c1_xyz - o_amap[oname]))
                        if d < best_d:
                            best_d = d
                            best_o = o_amap[oname]
            if best_o is None:
                missing_inter_bond = True
                continue
            inter_bonds.append(best_d)
            partner_xyz[cid] = best_o

    if inter_bonds:
        max_ib = float(max(inter_bonds))
        out["max_inter_sugar_bond"] = max_ib
        # Hard-fail #2: broken inter-sugar glycosidic bond (> 2.2 Å)
        if max_ib > float(max_inter_sugar_bond):
            out["stereo_hard_fail"] = True
            out["stereo_hard_fail_reasons"].append(
                f"broken_inter_sugar_bond:{max_ib:.2f}A>{max_inter_sugar_bond:.1f}A"
            )

    if out["stereo_hard_fail"]:
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0

    if not raw_af3_mode and int(out["binder_sugar_clash_22a"]) > 0:
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0

    # Full stereochemistry validation
    if t_chain.n_res == 0 or cg_xyz is None or nd2_xyz is None or r1_cid is None or missing_inter_bond:
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0
        return out

    # Tolerances: raw unrelaxed AF3 vs strict relaxed
    if raw_af3_mode:
        nd2_c1_lo, nd2_c1_hi = 1.10, 3.20
        ang_lo, ang_hi = 80.0, 160.0
        ib_lo, ib_hi = 1.15, 2.05
        plane_min = 0.10
        q_min = 0.25
        theta_4c1_max = 55.0
        theta_1c4_min = 125.0
        anomer_min = 0.05
    else:
        nd2_c1_lo, nd2_c1_hi = 1.35, 1.55
        ang_lo, ang_hi = 110.0, 130.0
        ib_lo, ib_hi = 1.35, 1.55
        plane_min = 0.15
        q_min = 0.35
        theta_4c1_max = 45.0
        theta_1c4_min = 135.0
        anomer_min = 0.15

    if not (nd2_c1_lo <= r1_nd2_c1 <= nd2_c1_hi):
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0
        return out

    r1_c1 = sugars[r1_cid][1]["C1"]
    v1 = cg_xyz - nd2_xyz
    v2 = r1_c1 - nd2_xyz
    denom_a = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom_a < 1e-9:
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0
        return out
    angle_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2)) / denom_a)))))
    if not (ang_lo <= angle_deg <= ang_hi):
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0
        return out

    if len(sugars) >= 2 and (not inter_bonds or any(d < ib_lo or d > ib_hi for d in inter_bonds)):
        out["glyco_stereo_ok"] = 0
        out["core_contacted_stereo_ok"] = 0
        return out

    contacted_sugars: set[str] = set()
    if len(m_chain.xyz) > 0:
        cut_an2 = float(contact_anomer_cutoff) ** 2
        for cid, g_chain in cx.glycan_chains.items():
            if len(g_chain.xyz) > 0:
                d2_sg = np.sum((m_chain.xyz[:, None, :] - g_chain.xyz[None, :, :]) ** 2, axis=-1)
                if bool(np.any(d2_sg < cut_an2)):
                    contacted_sugars.add(cid)

    core_stem_set = {str(c) for c in (core_stem_chains or ())}
    cp_order = ("O5", "C1", "C2", "C3", "C4", "C5")
    for cid, (ccd, amap) in sugars.items():
        if any(an not in amap for an in cp_order):
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
            out["all_sugars_anomer_ok"] = 0
            continue
        ring_pts = np.asarray([amap[an] for an in PYRANOSE_RING_ATOMS], dtype=np.float64)
        centered = ring_pts - ring_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        plane_rmsd = float(np.sqrt(np.mean((centered @ vt[-1]) ** 2)))
        if plane_rmsd < plane_min:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0

        q_val, theta_deg = _cremer_pople_pucker(np.asarray([amap[an] for an in cp_order], dtype=np.float64))
        exp_chair, exp_sign = EXPECTED_SUGAR_STEREO.get(ccd, ("4C1", +1))
        if math.isnan(theta_deg) or q_val < q_min:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
        if exp_chair == "4C1" and theta_deg > theta_4c1_max:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
        if exp_chair != "4C1" and theta_deg < theta_1c4_min:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0

        x_xyz = partner_xyz.get(cid)
        if x_xyz is None:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
            out["all_sugars_anomer_ok"] = 0
            continue
        vo5 = amap["O5"] - amap["C1"]
        vc2 = amap["C2"] - amap["C1"]
        vx = x_xyz - amap["C1"]
        denom_v = float(np.linalg.norm(vo5) * np.linalg.norm(vc2) * np.linalg.norm(vx))
        if denom_v < 1e-9:
            out["glyco_stereo_ok"] = 0
            out["core_contacted_stereo_ok"] = 0
            out["all_sugars_anomer_ok"] = 0
            continue
        ascore = float(np.dot(np.cross(vo5, vc2), vx) / denom_v)
        anomer_bad = (exp_sign > 0 and ascore < anomer_min) or (exp_sign < 0 and ascore > -anomer_min)
        if anomer_bad:
            out["all_sugars_anomer_ok"] = 0
            is_scoped = (cid == r1_cid) or (cid in core_stem_set) or (cid in contacted_sugars)
            if is_scoped:
                out["glyco_stereo_ok"] = 0
                out["core_contacted_stereo_ok"] = 0
                out["stereo_hard_fail"] = True
                out["stereo_hard_fail_reasons"].append(f"anomer_flip:{cid}:{ccd}:{ascore:+.3f}")
            else:
                out["peripheral_anomer_flips"] = int(out["peripheral_anomer_flips"]) + 1
                out["peripheral_anomer_flip_chains"].append(cid)
                if not raw_af3_mode:
                    out["glyco_stereo_ok"] = 0

    return out


def compute_glyco_stereo_ok(
    cx: ComplexCoords,
    anchor_res_1based: int | None = None,
    expected_n_sugars: int | None = None,
    target_chain: str = "A",
    *,
    raw_af3_mode: bool = True,
) -> int:
    """Validate N-glycan attachment, no O1 leak, glycosidic bonds, Cremer-Pople pucker, and C1 anomer.

    Returns 1 if valid (or bare without expected glycan), 0 on missing atoms or stereochemical violation.
    """
    res = evaluate_glyco_stereo(
        cx,
        anchor_res_1based=anchor_res_1based,
        expected_n_sugars=expected_n_sugars,
        target_chain=target_chain,
        raw_af3_mode=raw_af3_mode,
    )
    return int(res["glyco_stereo_ok"])


def compute_rg_ratio(chain: ChainAtoms) -> float:
    """Radius of gyration relative to compact globule baseline 2.2 * N^0.38."""
    ca = chain.ca_coords()
    if len(ca) == 0:
        return 1.0
    rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
    return rg / (2.2 * (len(ca) ** 0.38))


def compute_contact_score(
    cx: ComplexCoords,
    mutable_chain: str = "B",
    cutoff: float = 14.0,
    k: int = 10,
) -> float:
    """ColabDesign-style CB-CB interface contact loss in [0, 1] (0 = tight contact, 1 = no contact)."""
    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    m_cb = m_chain.cb_or_ca_coords()
    if len(m_cb) == 0:
        return 1.0
    other_cbs = [
        c.cb_or_ca_coords()
        for cid, c in cx.all_chains.items()
        if cid != mutable_chain and c.n_res > 0
    ]
    if not other_cbs:
        return 0.0
    o_cb = np.vstack(other_cbs)
    d = np.linalg.norm(m_cb[:, None, :] - o_cb[None, :, :], axis=-1).min(axis=1)
    return float(np.mean(np.minimum(np.sort(d)[:k], cutoff)) / cutoff)


def compute_plddt(
    confidences: Mapping[str, Any],
    chain_id: str | Sequence[str] | None = None,
) -> float:
    """Compute mean atom pLDDT normalized to [0, 1] across `chain_id`(s) if provided, else full complex."""
    plddts = confidences.get("atom_plddts")
    if not plddts:
        return 0.0
    arr = np.asarray(plddts, dtype=np.float64)
    if chain_id is not None and confidences.get("atom_chain_ids"):
        wanted = {chain_id} if isinstance(chain_id, str) else set(chain_id)
        mask = np.array([c in wanted for c in confidences["atom_chain_ids"]], dtype=bool)
        if mask.any():
            arr = arr[mask]
    mean_val = float(np.mean(arr))
    return mean_val / 100.0 if mean_val > 1.0 else mean_val


def extract_token_coords(
    cx: ComplexCoords,
    token_chain_ids: Sequence[str],
    protein_chains: Sequence[str] = ("A", "B"),
) -> np.ndarray | None:
    """Build [N_tok, 3] representative token coordinates aligned to AF3 `token_chain_ids`.

    Protein chains use CB (or CA for GLY); ligand/glycan chains use each heavy atom coordinate in order.
    """
    if not token_chain_ids:
        return None
    prot_set = set(protein_chains)
    per_chain: dict[str, np.ndarray] = {}
    for cid, c_atoms in cx.all_chains.items():
        if cid in prot_set:
            per_chain[cid] = c_atoms.cb_or_ca_coords()
        else:
            per_chain[cid] = c_atoms.xyz

    cursors: dict[str, int] = {}
    out: list[np.ndarray] = []
    for cid in token_chain_ids:
        arr = per_chain.get(cid)
        pos = cursors.get(cid, 0)
        if arr is None or pos >= len(arr):
            return None
        out.append(arr[pos])
        cursors[cid] = pos + 1
    return np.asarray(out, dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class CTLDClashRef:
    """Pre-parsed reference intact arm2 structure split into Sushi4 CA & non-Sushi4 CTLD atoms."""

    s4_ca: np.ndarray  # [n_s4, 3], e.g. A139..201
    ctld_heavy_xyz: np.ndarray  # [n_hv, 3], chain A heavy atoms outside s4_range
    ctld_ca_xyz: np.ndarray  # [n_ca, 3], chain A CA atoms outside s4_range
    s4_range: tuple[int, int]


def load_ctld_clash_ref(
    ref_cif: str | Path,
    s4_range: Sequence[int] = (139, 201),
    chain_id: str = "A",
    exclude_ranges: Sequence[Sequence[int]] | None = None,
) -> CTLDClashRef:
    """Load intact reference CIF/PDB once, splitting Sushi4 CA (`s4_range`) vs non-anchor clash atoms.

    Any residues inside `exclude_ranges` (list of `[lo, hi]` inclusive residue spans on `chain_id`,
    e.g. `[[305, 399]]` for LCCL in Track A-v3 Pocket #1) are excluded from `ctld_heavy_xyz` and
    `ctld_ca_xyz` alongside `s4_range`.
    """
    if len(s4_range) != 2:
        raise ValueError(f"ctld_s4_ref_range must have 2 elements, got {s4_range!r}")
    lo, hi = int(s4_range[0]), int(s4_range[1])
    excl_spans: list[tuple[int, int]] = []
    for span in exclude_ranges or ():
        if len(span) != 2:
            raise ValueError(f"Each ctld_exclude_ranges entry must have 2 elements, got {span!r}")
        excl_spans.append((int(span[0]), int(span[1])))
    cx = load_structure(ref_cif, target_chain=chain_id, binder_chain="B")
    ref_chain = cx.all_chains.get(chain_id, cx.target)
    if ref_chain.n_res == 0:
        raise ValueError(f"Chain {chain_id!r} not found or empty in CTLD clash reference {ref_cif}")

    s4_ca_list: list[np.ndarray] = []
    ctld_ca_list: list[np.ndarray] = []
    ctld_hv_indices: list[int] = []

    for r_idx, rid in enumerate(ref_chain.resids):
        atom_idx = ref_chain._res_atom_indices[r_idx]
        ca_pt = ref_chain._atom_coord(r_idx, "CA")
        if lo <= rid <= hi:
            if ca_pt is not None:
                s4_ca_list.append(ca_pt)
        elif any(elo <= rid <= ehi for elo, ehi in excl_spans):
            continue
        else:
            ctld_hv_indices.extend(int(i) for i in atom_idx)
            if ca_pt is not None:
                ctld_ca_list.append(ca_pt)

    s4_ca = np.asarray(s4_ca_list, dtype=np.float64).reshape((-1, 3))
    ctld_ca = np.asarray(ctld_ca_list, dtype=np.float64).reshape((-1, 3))
    ctld_hv = (
        ref_chain.xyz[ctld_hv_indices]
        if ctld_hv_indices
        else np.zeros((0, 3), dtype=np.float64)
    )
    return CTLDClashRef(
        s4_ca=s4_ca,
        ctld_heavy_xyz=ctld_hv,
        ctld_ca_xyz=ctld_ca,
        s4_range=(lo, hi),
    )


def compute_ctld_clashes(
    pred_cx: ComplexCoords,
    ctld_ref: CTLDClashRef,
    target_chain: str = "A",
    binder_chain: str = "B",
    hv_cutoff: float = 2.5,
    ca_cutoff: float = 3.8,
    pred_s4_range: Sequence[int] | str | None = None,
) -> dict[str, int]:
    """Rigidly align predicted Sushi4 CA onto `ctld_ref.s4_ca` and count binder-vs-CTLD clashes.

    Always computes exact standard intact-clash counts (`ctld_hv25 < 2.5 A`, `ctld_ca38 < 3.8 A`,
    `intact_clash_ok`) alongside buffered penalty counts (`ctld_hv_buf < hv_cutoff`,
    `ctld_ca_buf < ca_cutoff`). Optional `pred_s4_range` (e.g. `[10, 72]` for 86-aa Sushi4+neck)
    selects the 1-based residue range in `pred_cx` before Kabsch alignment onto `ctld_ref.s4_ca`.
    """
    t_chain = pred_cx.all_chains.get(target_chain, pred_cx.target)
    b_chain = pred_cx.all_chains.get(binder_chain, pred_cx.binder)
    if (
        t_chain.n_res == 0
        or b_chain.n_res == 0
        or len(ctld_ref.s4_ca) == 0
        or len(ctld_ref.ctld_heavy_xyz) == 0
    ):
        return {
            "ctld_hv25": 0,
            "ctld_ca38": 0,
            "ctld_hv_buf": 0,
            "ctld_ca_buf": 0,
            "intact_clash_ok": 1,
        }

    if pred_s4_range is not None:
        if isinstance(pred_s4_range, str):
            parts = [int(x.strip()) for x in pred_s4_range.split(",") if x.strip()]
        else:
            parts = [int(x) for x in pred_s4_range]
        if len(parts) != 2:
            raise ValueError(f"ctld_pred_s4_range must have 2 elements, got {pred_s4_range!r}")
        lo, hi = parts[0], parts[1]
        sub_ca = [
            pt
            for r_idx, rid in enumerate(t_chain.resids)
            if lo <= rid <= hi and (pt := t_chain._atom_coord(r_idx, "CA")) is not None
        ]
        if len(sub_ca) != len(ctld_ref.s4_ca):
            return {
                "ctld_hv25": 0,
                "ctld_ca38": 0,
                "ctld_hv_buf": 0,
                "ctld_ca_buf": 0,
                "intact_clash_ok": 1,
            }
        p_ca = np.asarray(sub_ca, dtype=np.float64)
    else:
        p_ca = t_chain.ca_coords()
        if len(p_ca) != len(ctld_ref.s4_ca):
            # Support predicted structures that already carry full-length arm2 numbering (s4_range)
            lo, hi = ctld_ref.s4_range
            sub_ca = [
                pt
                for r_idx, rid in enumerate(t_chain.resids)
                if lo <= rid <= hi and (pt := t_chain._atom_coord(r_idx, "CA")) is not None
            ]
            if len(sub_ca) == len(ctld_ref.s4_ca):
                p_ca = np.asarray(sub_ca, dtype=np.float64)
            else:
                return {
                    "ctld_hv25": 0,
                    "ctld_ca38": 0,
                    "ctld_hv_buf": 0,
                    "ctld_ca_buf": 0,
                    "intact_clash_ok": 1,
                }

    rot, mc, tc = kabsch_align(p_ca, ctld_ref.s4_ca)
    b_hv_aligned = (b_chain.xyz - mc) @ rot + tc
    d2_hv = np.sum(
        (b_hv_aligned[:, None, :] - ctld_ref.ctld_heavy_xyz[None, :, :]) ** 2,
        axis=-1,
    )
    ctld_hv25 = int(np.sum(d2_hv < 2.5 ** 2))
    ctld_hv_buf = int(np.sum(d2_hv < float(hv_cutoff) ** 2))

    b_ca = b_chain.ca_coords()
    if len(b_ca) > 0 and len(ctld_ref.ctld_ca_xyz) > 0:
        b_ca_aligned = (b_ca - mc) @ rot + tc
        d2_ca = np.sum(
            (b_ca_aligned[:, None, :] - ctld_ref.ctld_ca_xyz[None, :, :]) ** 2,
            axis=-1,
        )
        ctld_ca38 = int(np.sum(d2_ca < 3.8 ** 2))
        ctld_ca_buf = int(np.sum(d2_ca < float(ca_cutoff) ** 2))
    else:
        ctld_ca38 = 0
        ctld_ca_buf = 0

    return {
        "ctld_hv25": ctld_hv25,
        "ctld_ca38": ctld_ca38,
        "ctld_hv_buf": ctld_hv_buf,
        "ctld_ca_buf": ctld_ca_buf,
        "intact_clash_ok": int(ctld_hv25 == 0 and ctld_ca38 == 0),
    }


# ---------------- Phase 2 Hardening Utilities ----------------
def compute_apo_vs_holo_ca_rmsd(
    apo_cx: ComplexCoords,
    holo_cx: ComplexCoords,
    *,
    apo_chain: str = "A",
    holo_chain: str = "B",
) -> float:
    """Compute Kabsch-aligned CA RMSD (Å) between apo monomer chain and holo binder chain."""
    a_ch = apo_cx.all_chains.get(apo_chain, apo_cx.target if apo_cx.target.n_res > 0 else apo_cx.binder)
    h_ch = holo_cx.all_chains.get(holo_chain, holo_cx.binder)
    a_ca = a_ch.ca_coords()
    h_ca = h_ch.ca_coords()
    if len(a_ca) < 3 or len(a_ca) != len(h_ca):
        return float("nan")
    rot, mc, tc = kabsch_align(a_ca, h_ca)
    aligned = (a_ca - mc) @ rot + tc
    return float(np.sqrt(np.mean(np.sum((aligned - h_ca) ** 2, axis=1))))


_POCKET_POLAR_AROMATIC_AA3: frozenset[str] = frozenset(
    {"ASP", "GLU", "ASN", "GLN", "HIS", "HID", "HIE", "HIP", "LYS", "ARG", "SER", "THR", "TYR", "TRP", "PHE"}
)
_BACKBONE_HEAVY_ATOMS: frozenset[str] = frozenset({"N", "CA", "C", "O", "OXT"})
# Simultaneous symmetric terminal swaps (180-deg torsion flips):
#   ASP OD1/OD2, GLU OE1/OE2, ARG NH1/NH2, PHE CD1/CD2+CE1/CE2, TYR CD1/CD2+CE1/CE2
_SYMMETRIC_SC_SWAPS: dict[str, tuple[tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
}


def compute_apo_vs_holo_pocket_sc_rmsd(
    apo_cx: ComplexCoords,
    holo_cx: ComplexCoords,
    *,
    apo_chain: str = "A",
    holo_chain: str = "B",
    glycan_chains: Sequence[str] | None = None,
    pocket_cutoff_A: float = 5.0,
) -> tuple[float, int]:
    """Compute symmetry-aware heavy-atom sidechain RMSD (A) of 1st-shell polar/aromatic pocket residues.

    1. Kabsch-align `apo` binder onto `holo` binder using backbone `CA` atoms.
    2. Select holo binder residues `<= pocket_cutoff_A` (5.0 A) of glycans whose AA is polar
       (`D,E,N,Q,H,K,R,S,T,Y,W`) or aromatic (`W,Y,F,H`).
    3. Compute minimum permutation heavy-atom sidechain RMSD over symmetric terminal flips
       (`ASP OD1/OD2`, `GLU OE1/OE2`, `PHE CD1/CD2+CE1/CE2`, `TYR CD1/CD2+CE1/CE2`, `ARG NH1/NH2`),
       returning `(rmsd_A, n_pocket_res)`.
    """
    a_ch = apo_cx.all_chains.get(apo_chain, apo_cx.target if apo_cx.target.n_res > 0 else apo_cx.binder)
    h_ch = holo_cx.all_chains.get(holo_chain, holo_cx.binder)
    a_ca = a_ch.ca_coords()
    h_ca = h_ch.ca_coords()
    if len(a_ca) < 3 or len(a_ca) != len(h_ca):
        return (0.0, 0)

    gly_ids = (
        [c for c in glycan_chains if c in holo_cx.glycan_chains]
        if glycan_chains is not None
        else sorted(holo_cx.glycan_chains.keys())
    )
    g_parts = [holo_cx.glycan_chains[c].xyz for c in gly_ids if len(holo_cx.glycan_chains[c].xyz) > 0]
    if not g_parts:
        return (0.0, 0)
    g_xyz = np.vstack(g_parts)

    rot, mc, tc = kabsch_align(a_ca, h_ca)
    a_xyz_aligned = (a_ch.xyz - mc) @ rot + tc

    total_sse = 0.0
    total_atoms = 0
    n_pocket_res = 0
    n_res_cmp = min(a_ch.n_res, h_ch.n_res)

    for r_idx in range(n_res_cmp):
        rn_h = h_ch.resnames[r_idx].upper()
        rn_a = a_ch.resnames[r_idx].upper()
        if rn_h not in _POCKET_POLAR_AROMATIC_AA3 or rn_a != rn_h:
            continue
        h_aidx = h_ch._res_atom_indices[r_idx]
        if len(h_aidx) == 0:
            continue
        min_dg = float(np.min(np.linalg.norm(h_ch.xyz[h_aidx][:, None, :] - g_xyz[None, :, :], axis=-1)))
        if min_dg > float(pocket_cutoff_A):
            continue

        h_sc: dict[str, np.ndarray] = {}
        for idx in h_aidx:
            an = h_ch.atom_names[int(idx)].strip().upper()
            el = h_ch.elements[int(idx)].upper()
            if an not in _BACKBONE_HEAVY_ATOMS and el not in ("H", "D"):
                h_sc[an] = h_ch.xyz[int(idx)]

        a_sc: dict[str, np.ndarray] = {}
        for idx in a_ch._res_atom_indices[r_idx]:
            an = a_ch.atom_names[int(idx)].strip().upper()
            el = a_ch.elements[int(idx)].upper()
            if an not in _BACKBONE_HEAVY_ATOMS and el not in ("H", "D"):
                a_sc[an] = a_xyz_aligned[int(idx)]

        shared = sorted(set(h_sc.keys()) & set(a_sc.keys()))
        if not shared:
            continue

        n_pocket_res += 1
        total_atoms += len(shared)

        id_sse = float(sum(np.sum((a_sc[an] - h_sc[an]) ** 2) for an in shared))
        best_sse = id_sse
        swaps = _SYMMETRIC_SC_SWAPS.get(rn_h)
        if swaps and all(u in shared and v in shared for u, v in swaps):
            swap_map = {an: an for an in shared}
            for u, v in swaps:
                swap_map[u] = v
                swap_map[v] = u
            flip_sse = float(sum(np.sum((a_sc[swap_map[an]] - h_sc[an]) ** 2) for an in shared))
            if flip_sse < best_sse:
                best_sse = flip_sse
        total_sse += best_sse

    if n_pocket_res == 0 or total_atoms == 0:
        return (0.0, 0)
    return (float(np.sqrt(total_sse / float(total_atoms))), int(n_pocket_res))


def compute_glycan_burial_and_unsat_oh(
    cx: ComplexCoords,
    *,
    mutable_chain: str = "B",
    target_chain: str = "A",
    target_glycan_chains: Sequence[str] | None = None,
    anchor_res_1based: int | None = None,
    hbond_cutoff: float = 3.5,
    burial_rel_thresh: float = 0.25,
    probe: float = 1.4,
) -> dict[str, Any]:
    """Compute glycan SASA burial fractions (`f_bur_subepitope`, `top2_contacted_f_bur_gly`) and buried unsatisfied -OH.

    Uses pure-NumPy Shrake-Rupley SASA (`af3_hall.solubility.atom_sasa`) in a single pass across all sugars.
    - `f_bur_subepitope` (= legacy `f_bur_gly`): `(SASA_{apo} - SASA_{holo}) / SASA_{apo}` over `target_glycan_chains`.
    - `top2_contacted_f_bur_gly`: mean per-sugar burial fraction across the top-2 most-buried non-root sugars
      (excluding root R1 anchored to ASN ND2, e.g. `D..N` in `A3G3F`).
    - A sugar oxygen in `target_glycan_chains` is counted in `buried_unsat_oh` if it was solvent-accessible
      in apo (`> 1.0 Å²`), becomes buried upon binder docking (`sasa_holo < burial_rel_thresh * sasa_apo` or
      `< 2.0 Å²` with `>= 3.0 Å²` burial), and lacks any protein or inter-sugar polar (`N`/`O`) partner `<= hbond_cutoff`.
    """
    from .solubility import VDW, atom_sasa

    zero: dict[str, Any] = {
        "f_bur_gly": 0.0,
        "f_bur_subepitope": 0.0,
        "top2_contacted_f_bur_gly": 0.0,
        "top2_buried_sugars": [],
        "buried_unsat_oh": 0,
        "glycan_sasa_apo": 0.0,
        "glycan_sasa_holo": 0.0,
        "glycan_sasa_buried": 0.0,
    }
    if not cx.glycan_chains:
        return zero

    sel_cids = (
        [cid for cid in target_glycan_chains if cid in cx.glycan_chains]
        if target_glycan_chains is not None
        else sorted(cx.glycan_chains)
    )
    if not sel_cids:
        return zero

    g_xyz_parts: list[np.ndarray] = []
    g_rad_parts: list[np.ndarray] = []
    g_el_list: list[str] = []
    g_cid_list: list[str] = []
    chain_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for cid in sel_cids:
        ch = cx.glycan_chains[cid]
        if len(ch.xyz) == 0:
            continue
        g_xyz_parts.append(ch.xyz)
        g_rad_parts.append(np.array([VDW.get(e, 1.70) for e in ch.elements], dtype=np.float64))
        g_el_list.extend(ch.elements)
        g_cid_list.extend([cid] * len(ch.xyz))
        chain_slices[cid] = (cursor, cursor + len(ch.xyz))
        cursor += len(ch.xyz)
    if not g_xyz_parts:
        return zero

    g_xyz = np.vstack(g_xyz_parts)
    g_rad = np.concatenate(g_rad_parts)
    n_g = len(g_xyz)

    # Other non-selected glycan chains + target chain form the apo glycan context
    apo_xyz_parts: list[np.ndarray] = [g_xyz]
    apo_rad_parts: list[np.ndarray] = [g_rad]
    for cid in sorted(cx.glycan_chains):
        if cid in sel_cids:
            continue
        ch = cx.glycan_chains[cid]
        if len(ch.xyz) > 0:
            apo_xyz_parts.append(ch.xyz)
            apo_rad_parts.append(np.array([VDW.get(e, 1.70) for e in ch.elements], dtype=np.float64))
            chain_slices[cid] = (cursor, cursor + len(ch.xyz))
            cursor += len(ch.xyz)
    n_all_gly = cursor

    t_chain = cx.all_chains.get(target_chain, cx.target)
    if t_chain.chain_id != mutable_chain and len(t_chain.xyz) > 0:
        apo_xyz_parts.append(t_chain.xyz)
        apo_rad_parts.append(np.array([VDW.get(e, 1.70) for e in t_chain.elements], dtype=np.float64))

    apo_xyz = np.vstack(apo_xyz_parts)
    apo_rad = np.concatenate(apo_rad_parts)
    sasa_apo_all = atom_sasa(apo_xyz, apo_rad, probe=probe)
    sasa_apo = sasa_apo_all[:n_g]

    m_chain = cx.all_chains.get(mutable_chain, cx.binder)
    if len(m_chain.xyz) == 0:
        tot_apo = float(np.sum(sasa_apo))
        return {
            "f_bur_gly": 0.0,
            "f_bur_subepitope": 0.0,
            "top2_contacted_f_bur_gly": 0.0,
            "top2_buried_sugars": [],
            "buried_unsat_oh": 0,
            "glycan_sasa_apo": round(tot_apo, 3),
            "glycan_sasa_holo": round(tot_apo, 3),
            "glycan_sasa_buried": 0.0,
        }

    m_rad = np.array([VDW.get(e, 1.70) for e in m_chain.elements], dtype=np.float64)
    holo_xyz = np.vstack([apo_xyz, m_chain.xyz])
    holo_rad = np.concatenate([apo_rad, m_rad])
    sasa_holo_all = atom_sasa(holo_xyz, holo_rad, probe=probe)[:n_all_gly]
    sasa_holo = sasa_holo_all[:n_g]

    tot_apo = float(np.sum(sasa_apo))
    tot_holo = float(np.sum(sasa_holo))
    buried = max(0.0, tot_apo - tot_holo)
    f_bur_sub = float(min(1.0, max(0.0, buried / max(1e-6, tot_apo)))) if tot_apo > 1e-6 else 0.0

    # Identify root sugar R1 (nearest C1 to anchor ASN ND2 on target_chain; fallback first chain if multi-sugar)
    r1_cid: str | None = None
    if len(chain_slices) >= 2:
        nd2_xyz: np.ndarray | None = None
        if t_chain.n_res > 0:
            if anchor_res_1based is not None:
                for r_idx, rid in enumerate(t_chain.resids):
                    if rid == int(anchor_res_1based) and t_chain.resnames[r_idx] == "ASN":
                        nd2_xyz = t_chain._atom_coord(r_idx, "ND2")
                        break
            if nd2_xyz is None:
                best_asn_d = float("inf")
                for r_idx, rn in enumerate(t_chain.resnames):
                    if rn != "ASN":
                        continue
                    nd2 = t_chain._atom_coord(r_idx, "ND2")
                    if nd2 is None:
                        continue
                    for gch in cx.glycan_chains.values():
                        c1 = gch._atom_coord(0, "C1")
                        if c1 is not None:
                            d = float(np.linalg.norm(nd2 - c1))
                            if d < best_asn_d:
                                best_asn_d = d
                                nd2_xyz = nd2
        if nd2_xyz is not None:
            best_d = float("inf")
            for cid in chain_slices:
                c1 = cx.glycan_chains[cid]._atom_coord(0, "C1")
                if c1 is not None:
                    d = float(np.linalg.norm(nd2_xyz - c1))
                    if d < best_d:
                        best_d = d
                        r1_cid = cid
        if r1_cid is None:
            r1_cid = sorted(chain_slices)[0]

    per_sugar_burial: list[tuple[float, str]] = []
    for cid, (s_idx, e_idx) in chain_slices.items():
        if r1_cid is not None and cid == r1_cid:
            continue
        sa_c = float(np.sum(sasa_apo_all[s_idx:e_idx]))
        sh_c = float(np.sum(sasa_holo_all[s_idx:e_idx]))
        fb_c = float(min(1.0, max(0.0, (sa_c - sh_c) / max(1e-6, sa_c)))) if sa_c > 1e-6 else 0.0
        per_sugar_burial.append((fb_c, cid))

    if per_sugar_burial:
        per_sugar_burial.sort(key=lambda x: (-x[0], x[1]))
        top_k = per_sugar_burial[:2]
        top2_f_bur = float(sum(v for v, _ in top_k) / len(top_k))
        top2_cids = [c for _, c in top_k]
    else:
        top2_f_bur = f_bur_sub
        top2_cids = list(sel_cids[:2])

    # Collect external polar partners (binder N/O + target N/O + other sugar N/O)
    prot_pol_parts: list[np.ndarray] = []
    for ch in (m_chain, t_chain):
        if len(ch.xyz) == 0:
            continue
        p_idx = [i for i, e in enumerate(ch.elements) if e in POLAR_ELEMENTS]
        if p_idx:
            prot_pol_parts.append(ch.xyz[p_idx])
    prot_pol_xyz = np.vstack(prot_pol_parts) if prot_pol_parts else np.zeros((0, 3), dtype=np.float64)

    # Per-chain sugar polar atoms (for inter-sugar H-bond satisfaction)
    sugar_pol_by_cid: dict[str, np.ndarray] = {}
    for cid, ch in cx.glycan_chains.items():
        p_idx = [i for i, e in enumerate(ch.elements) if e in POLAR_ELEMENTS]
        if p_idx:
            sugar_pol_by_cid[cid] = ch.xyz[p_idx]

    cut2 = float(hbond_cutoff) ** 2
    buried_unsat = 0
    for idx in range(n_g):
        if g_el_list[idx] != "O":
            continue
        sa = float(sasa_apo[idx])
        sh = float(sasa_holo[idx])
        if sa <= 1.0:
            continue
        is_buried = (sh < float(burial_rel_thresh) * sa) or (sh < 2.0 and (sa - sh) >= 3.0)
        if not is_buried:
            continue
        pt = g_xyz[idx]
        satisfied = False
        if len(prot_pol_xyz) > 0:
            if float(np.min(np.sum((prot_pol_xyz - pt) ** 2, axis=1))) <= cut2:
                satisfied = True
        if not satisfied:
            my_cid = g_cid_list[idx]
            for ocid, opts in sugar_pol_by_cid.items():
                if ocid == my_cid:
                    continue
                if float(np.min(np.sum((opts - pt) ** 2, axis=1))) <= cut2:
                    satisfied = True
                    break
        if not satisfied:
            buried_unsat += 1

    return {
        "f_bur_gly": round(f_bur_sub, 4),
        "f_bur_subepitope": round(f_bur_sub, 4),
        "top2_contacted_f_bur_gly": round(top2_f_bur, 4),
        "top2_buried_sugars": top2_cids,
        "buried_unsat_oh": int(buried_unsat),
        "glycan_sasa_apo": round(tot_apo, 3),
        "glycan_sasa_holo": round(tot_holo, 3),
        "glycan_sasa_buried": round(buried, 3),
    }


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -1.0 * (p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    b1_n = float(np.linalg.norm(b1))
    if b1_n < 1e-9:
        return 0.0
    b1_u = b1 / b1_n
    v = b0 - np.dot(b0, b1_u) * b1_u
    w = b2 - np.dot(b2, b1_u) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return float(math.degrees(math.atan2(y, x)))


def _contiguous_run_lengths(seq: Sequence[str], target: str, min_len: int) -> list[int]:
    runs: list[int] = []
    cur = 0
    for code in seq:
        if code == target:
            cur += 1
        else:
            if cur >= min_len:
                runs.append(cur)
            cur = 0
    if cur >= min_len:
        runs.append(cur)
    return runs


def compute_ss_rigidity_metrics(
    cx_or_chain: ComplexCoords | ChainAtoms,
    mutable_chain: str = "B",
) -> dict[str, Any]:
    """Pure-Python/NumPy secondary-structure & rigidity guard (`ss_frac`, `n_ss_segments`, `max_single_helix_frac`, `rg_norm`).

    Uses backbone phi/psi Ramachandran windows matching `scripts/colab/colab_common.py`, with a
    CA i->i+3/i+4 geometry fallback if backbone `N`/`C` atoms are absent.
    """
    chain = (
        cx_or_chain
        if isinstance(cx_or_chain, ChainAtoms)
        else cx_or_chain.all_chains.get(mutable_chain, cx_or_chain.binder)
    )
    n_res = chain.n_res
    zero = {
        "n_res": int(n_res),
        "rg": 0.0,
        "rg_norm": 0.0,
        "ss_frac": 0.0,
        "n_ss_segments": 0,
        "max_single_helix_frac": 0.0,
        "rigidity_ok": 1 if n_res < 10 else 0,
    }
    if n_res < 10:
        return zero

    ca_pts = chain.ca_coords()
    if len(ca_pts) < 10:
        return zero

    rg = float(np.sqrt(np.mean(np.sum((ca_pts - ca_pts.mean(axis=0)) ** 2, axis=1))))
    rg_norm = rg / (float(len(ca_pts)) ** 0.38)

    n_pts = [chain._atom_coord(i, "N") for i in range(n_res)]
    ca_list = [chain._atom_coord(i, "CA") for i in range(n_res)]
    c_pts = [chain._atom_coord(i, "C") for i in range(n_res)]
    has_bb = sum(
        1 for i in range(n_res) if n_pts[i] is not None and ca_list[i] is not None and c_pts[i] is not None
    ) >= int(0.8 * n_res)

    ss_codes: list[str] = []
    if has_bb:
        for i in range(n_res):
            if n_pts[i] is None or ca_list[i] is None or c_pts[i] is None:
                ss_codes.append("L")
                continue
            phi = (
                _dihedral_deg(c_pts[i - 1], n_pts[i], ca_list[i], c_pts[i])
                if i > 0 and c_pts[i - 1] is not None
                else -65.0
            )
            psi = (
                _dihedral_deg(n_pts[i], ca_list[i], c_pts[i], n_pts[i + 1])
                if i + 1 < n_res and n_pts[i + 1] is not None
                else -40.0
            )
            if -120.0 <= phi <= -25.0 and -80.0 <= psi <= 15.0:
                ss_codes.append("H")
            elif -175.0 <= phi <= -60.0 and (65.0 <= psi <= 180.0 or -180.0 <= psi <= -140.0):
                ss_codes.append("E")
            else:
                ss_codes.append("L")
    else:
        # Pure-CA fallback using i->i+2 / i->i+3 distances (helix ~5.1-5.8 A / ~5.0-6.2 A, strand ~6.2-7.4 A / ~9.2-11.2 A)
        m = len(ca_pts)
        for i in range(m):
            d2 = float(np.linalg.norm(ca_pts[min(m - 1, i + 2)] - ca_pts[max(0, i)])) if i + 2 < m else 0.0
            d3 = float(np.linalg.norm(ca_pts[min(m - 1, i + 3)] - ca_pts[max(0, i)])) if i + 3 < m else 0.0
            if 4.7 <= d2 <= 5.9 and 4.5 <= d3 <= 6.2:
                ss_codes.append("H")
            elif 6.0 <= d2 <= 7.5 and 8.8 <= d3 <= 11.5:
                ss_codes.append("E")
            else:
                ss_codes.append("L")

    helix_runs = _contiguous_run_lengths(ss_codes, "H", 5)
    sheet_runs = _contiguous_run_lengths(ss_codes, "E", 3)
    n_ss_segments = len(helix_runs) + len(sheet_runs)
    ss_frac = float(sum(helix_runs) + sum(sheet_runs)) / float(len(ss_codes))
    max_single_helix_frac = (float(max(helix_runs)) / float(len(ss_codes))) if helix_runs else 0.0
    rigidity_ok = int(
        ss_frac >= 0.55
        and n_ss_segments >= 3
        and max_single_helix_frac <= 0.55
        and rg_norm <= 2.55
    )
    return {
        "n_res": int(len(ca_pts)),
        "rg": round(rg, 4),
        "rg_norm": round(rg_norm, 4),
        "ss_frac": round(ss_frac, 4),
        "n_ss_segments": int(n_ss_segments),
        "max_single_helix_frac": round(max_single_helix_frac, 4),
        "rigidity_ok": rigidity_ok,
    }


@dataclasses.dataclass(frozen=True)
class FullBareStericMap:
    """Pre-indexed whole-enzyme steric exclusion map (< 1 ms KDTree clash query after Sushi4 Kabsch alignment)."""

    s4_ca: np.ndarray  # [n_s4, 3], e.g. Factor C Sushi4 (549..632)
    domain_heavy_xyz: np.ndarray  # [n_hv, 3], intact Factor C heavy atoms excluding Sushi4 & flexible 630..669
    s4_range: tuple[int, int]
    exclude_ranges: tuple[tuple[int, int], ...]
    kdtree: Any = None  # scipy.spatial.cKDTree when scipy is available


def load_full_bare_steric_map(
    ref_cif: str | Path,
    s4_range: Sequence[int] = (549, 632),
    exclude_ranges: Sequence[Sequence[int]] = ((549, 632), (630, 669)),
    chain_id: str = "A",
) -> FullBareStericMap:
    """Load intact Factor C `full_bare_model.cif` once and build a fast KDTree over non-excluded domains."""
    if len(s4_range) != 2:
        raise ValueError(f"s4_range must have 2 elements, got {s4_range!r}")
    s4_lo, s4_hi = int(s4_range[0]), int(s4_range[1])
    excl: list[tuple[int, int]] = [(s4_lo, s4_hi)]
    for rng in exclude_ranges or ():
        if len(rng) != 2:
            raise ValueError(f"Each exclude_range must have 2 elements, got {rng!r}")
        excl.append((int(rng[0]), int(rng[1])))

    cx = load_structure(ref_cif, target_chain=chain_id, binder_chain=chain_id)
    ch = cx.all_chains.get(chain_id, cx.target)
    if ch.n_res == 0:
        raise ValueError(f"Chain {chain_id!r} not found in full_bare_model CIF {ref_cif}")

    s4_ca_pts: list[np.ndarray] = []
    dom_hv_pts: list[np.ndarray] = []
    for r_idx, rid in enumerate(ch.resids):
        r_int = int(rid)
        if s4_lo <= r_int <= s4_hi:
            ca = ch._atom_coord(r_idx, "CA")
            if ca is not None:
                s4_ca_pts.append(ca)
        if any(lo <= r_int <= hi for lo, hi in excl):
            continue
        atom_idx = ch._res_atom_indices[r_idx]
        if len(atom_idx) > 0:
            dom_hv_pts.append(ch.xyz[atom_idx])

    if len(s4_ca_pts) < 3:
        raise ValueError(f"Too few Sushi4 CA atoms ({len(s4_ca_pts)}) in {ref_cif} range {s4_range}")
    dom_xyz = np.vstack(dom_hv_pts) if dom_hv_pts else np.zeros((0, 3), dtype=np.float64)

    tree: Any = None
    if len(dom_xyz) > 0:
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(dom_xyz)
        except ImportError:
            tree = None

    return FullBareStericMap(
        s4_ca=np.asarray(s4_ca_pts, dtype=np.float64),
        domain_heavy_xyz=dom_xyz,
        s4_range=(s4_lo, s4_hi),
        exclude_ranges=tuple(excl),
        kdtree=tree,
    )


def compute_full_bare_steric_clashes(
    pred_cx: ComplexCoords,
    steric_map: FullBareStericMap,
    *,
    pred_s4_range: Sequence[int] | None = None,
    cutoff: float = 3.0,
    target_chain: str = "A",
    binder_chain: str = "B",
) -> dict[str, Any]:
    """Kabsch-align target Sushi4 onto `steric_map` and count binder heavy atoms `< cutoff` Å from intact Factor C."""
    zero = {
        "full_bare_clash_atoms": 0,
        "full_bare_min_dist": 99.9,
        "full_bare_clash_ok": 1,
    }
    t_chain = pred_cx.all_chains.get(target_chain, pred_cx.target)
    b_chain = pred_cx.all_chains.get(binder_chain, pred_cx.binder)
    if t_chain.n_res == 0 or len(b_chain.xyz) == 0 or len(steric_map.domain_heavy_xyz) == 0:
        return zero

    p_ca: np.ndarray | None = None
    expected_n = len(steric_map.s4_ca)
    if pred_s4_range is not None:
        if len(pred_s4_range) != 2:
            raise ValueError(f"pred_s4_range must have 2 elements, got {pred_s4_range!r}")
        p_lo, p_hi = int(pred_s4_range[0]), int(pred_s4_range[1])
        sub = [
            pt
            for r_idx, rid in enumerate(t_chain.resids)
            if p_lo <= int(rid) <= p_hi and (pt := t_chain._atom_coord(r_idx, "CA")) is not None
        ]
        if len(sub) < 3 or len(sub) != expected_n:
            raise ValueError(
                f"FullBareStericMap alignment CA mismatch on chain {target_chain!r}: "
                f"pred_s4_range={pred_s4_range!r} has {len(sub)} CA atoms, expected {expected_n} "
                f"(steric_map s4_range={steric_map.s4_range})"
            )
        p_ca = np.asarray(sub, dtype=np.float64)
    else:
        full_ca = t_chain.ca_coords()
        if len(full_ca) == expected_n:
            p_ca = full_ca
        else:
            lo, hi = steric_map.s4_range
            sub = [
                pt
                for r_idx, rid in enumerate(t_chain.resids)
                if lo <= int(rid) <= hi and (pt := t_chain._atom_coord(r_idx, "CA")) is not None
            ]
            if len(sub) == expected_n:
                p_ca = np.asarray(sub, dtype=np.float64)
            else:
                raise ValueError(
                    f"FullBareStericMap alignment CA mismatch on chain {target_chain!r}: "
                    f"got {len(full_ca)} full CA atoms ({len(sub)} in s4_range={steric_map.s4_range}), "
                    f"expected {expected_n}; set matching full_bare_s4_range or full_bare_pred_s4_range"
                )

    if p_ca is None or len(p_ca) < 3:
        raise ValueError(
            f"FullBareStericMap requires >= 3 aligned Sushi4 CA atoms, got {0 if p_ca is None else len(p_ca)}"
        )

    rot, mc, tc = kabsch_align(p_ca, steric_map.s4_ca)
    b_aligned = (b_chain.xyz - mc) @ rot + tc

    cut = float(cutoff)
    if steric_map.kdtree is not None:
        dists, _ = steric_map.kdtree.query(b_aligned, distance_upper_bound=cut)
        n_clash = int(np.sum(dists < cut))
        finite = dists[np.isfinite(dists)]
        min_d = float(np.min(finite)) if len(finite) > 0 else cut + 1.0
    else:
        # Bounding-box prefilter pure-NumPy fallback
        b_min = b_aligned.min(axis=0) - cut
        b_max = b_aligned.max(axis=0) + cut
        dom = steric_map.domain_heavy_xyz
        mask = np.all((dom >= b_min) & (dom <= b_max), axis=1)
        cand = dom[mask]
        if len(cand) == 0:
            n_clash = 0
            min_d = 99.9
        else:
            d2 = np.sum((b_aligned[:, None, :] - cand[None, :, :]) ** 2, axis=-1)
            min_per_b = np.sqrt(np.min(d2, axis=1))
            n_clash = int(np.sum(min_per_b < cut))
            min_d = float(np.min(min_per_b))

    return {
        "full_bare_clash_atoms": n_clash,
        "full_bare_min_dist": round(min_d, 3),
        "full_bare_clash_ok": int(n_clash == 0),
    }


_CUT_SCAR_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
}
_POLAR_MITIGATION_AA: frozenset[str] = frozenset("STNQDEKR")
_LOCAL_DEFAULT_FULL_BARE_CIF = Path(__file__).resolve().parents[3] / "colab" / "inputs" / "full_bare_model.cif"
_WORK_DEFAULT_FULL_BARE_CIF = Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif")
_WORK_DEFAULT_FULL_BARE_CIFS: tuple[Path, ...] = (
    _WORK_DEFAULT_FULL_BARE_CIF,
    Path("<DATA_ROOT>/pd/inputs/full_bare_model.cif"),
    Path("<DATA_ROOT>/protein-design/colab/inputs/full_bare_model.cif"),
)


@functools.lru_cache(maxsize=4)
def _cached_full_bare_target_chain(resolved_cif: str, target_chain: str) -> ChainAtoms:
    cx = load_structure(resolved_cif, target_chain=target_chain, binder_chain=target_chain)
    return cx.all_chains.get(target_chain, cx.target)


def _subset_atom_sasa_exact(
    xyz: np.ndarray,
    radii: np.ndarray,
    query_indices: Sequence[int],
    *,
    probe: float = 1.4,
) -> np.ndarray:
    """Bit-for-bit Shrake-Rupley SASA for `query_indices` matching `af3_hall.solubility.atom_sasa`."""
    from .solubility import _POINTS

    q_idx = np.asarray(query_indices, dtype=np.int64)
    if len(q_idx) == 0 or len(xyz) == 0:
        return np.zeros((0,), dtype=np.float64)
    r_all = np.asarray(radii, dtype=np.float64) + float(probe)
    out = np.zeros((len(q_idx),), dtype=np.float64)
    all_idx = np.arange(len(xyz))
    for k, qi in enumerate(q_idx):
        d2 = np.sum((xyz - xyz[qi][None, :]) ** 2, axis=-1)
        nb = np.where((d2 < (r_all[qi] + r_all) ** 2) & (all_idx != qi))[0]
        surf = xyz[qi] + r_all[qi] * _POINTS
        if len(nb):
            dist2 = np.sum((surf[:, None, :] - xyz[nb][None, :, :]) ** 2, axis=-1)
            free = (dist2 >= (r_all[nb] ** 2)[None, :]).all(axis=1)
            frac = float(np.mean(free))
        else:
            frac = 1.0
        out[k] = 4.0 * math.pi * (r_all[qi] ** 2) * frac
    return out


def _read_seq_from_fasta_or_pdb(cfg: Mapping[str, Any]) -> str | None:
    if cfg.get("target_seq"):
        return str(cfg["target_seq"]).strip().upper()
    if cfg.get("target_fasta"):
        p = Path(str(cfg["target_fasta"]))
        if p.exists():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
            return "".join(lines).upper() or None
    if cfg.get("target_pdb"):
        p = Path(str(cfg["target_pdb"]))
        if p.exists():
            cx = load_structure(p, target_chain=str(cfg.get("target_chain", "A")), binder_chain=str(cfg.get("target_chain", "A")))
            ch = cx.all_chains.get(str(cfg.get("target_chain", "A")), cx.target)
            return "".join(_CUT_SCAR_AA3_TO_1.get(rn.upper(), "X") for rn in ch.resnames) or None
    for st in cfg.get("states") or ():
        for ent in st.get("chains") or ():
            if ent.get("type", "protein") == "protein" and not ent.get("mutable") and ent.get("sequence"):
                return str(ent["sequence"]).strip().upper()
    return None


def assert_target_cut_scar_clean(
    cfg: Mapping[str, Any] | None = None,
    *,
    target_seq: str | None = None,
    target_fasta: str | Path | None = None,
    full_bare_cif: str | Path | None = None,
    crop_range: Sequence[int] | None = None,
    target_msa_json: str | Path | None = None,
    glycan_site_residue: int | None = None,
    glycoform: str | None = None,
    target_chain: str = "A",
    max_delta_hyd_sasa_A2: float = 250.0,
    max_newly_buried_hyd: int = 2,
    min_msa_mask_fraction: float = 0.99,
) -> dict[str, Any]:
    """Hard preflight gate preventing broken disulfides, unmitigated hydrophobic cut scars, unmasked MSAs, or invalid sequons.

    Enforces:
      (a) Disulfide closure: every CYS inside `crop_range` (`target_crop_range`) has its SG-SG < 3.0 A partner inside `crop_range`.
      (b) Cut-scar SASA gate: unmitigated `delta_Hyd_SASA <= 250.0 A^2` and `n_newly_exposed_buried_hyd < 3`
          (positions mutated to polar `S/T/N/Q/D/E/K/R` vs WT `full_bare_cif` count as mitigated).
      (c) W10-05 MSA-mask parity: when `target_msa_json` is set, query row matches `target_seq` and every mutated
          position vs WT is masked (`'-'`) in >= 99% of homolog rows.
      (d) Sequon & range lock: `len(target_seq) == crop_range` span and `N[^P][ST]` at `glycan_site_residue`.
    """
    from .solubility import HYDROPHOBIC, MAX_ASA, VDW

    cfg_map = cfg or {}
    t_seq = str(target_seq).strip().upper() if target_seq else None
    if t_seq is None and target_fasta is not None:
        fp = Path(target_fasta)
        if fp.exists():
            lines = [ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
            t_seq = "".join(lines).upper() or None
    if t_seq is None and cfg_map:
        t_seq = _read_seq_from_fasta_or_pdb(cfg_map)

    fb_raw = full_bare_cif if full_bare_cif is not None else cfg_map.get("full_bare_steric_cif")
    inferred_crop: tuple[int, int] | None = None
    if fb_raw is None:
        tf_str = str(target_fasta or cfg_map.get("target_fasta") or "").lower()
        if "sushi4" in tf_str and t_seq is not None:
            for cand_fb in (_LOCAL_DEFAULT_FULL_BARE_CIF, *_WORK_DEFAULT_FULL_BARE_CIFS):
                if cand_fb.exists():
                    fb_raw = cand_fb
                    inferred_crop = (549, 632) if len(t_seq) == 84 else (549, 726)
                    break
    if fb_raw is None:
        return {"checked": False, "reason": "no_full_bare_steric_cif"}

    fb_path = Path(str(fb_raw))
    if not fb_path.exists():
        raise FileNotFoundError(f"full_bare_steric_cif not found: {fb_path}")
    if t_seq is None:
        return {"checked": False, "reason": "no_target_seq"}

    raw_rng = crop_range or cfg_map.get("target_crop_range") or cfg_map.get("full_bare_s4_range") or inferred_crop
    if raw_rng is None:
        raw_rng = (549, 632) if len(t_seq) == 84 else (549, 726)
    lo, hi = int(raw_rng[0]), int(raw_rng[1])
    if lo > hi:
        raise ValueError(f"Invalid crop_range ({lo}, {hi})")

    t_chain_id = str(cfg_map.get("target_chain") or target_chain or "A")
    fb_ch = _cached_full_bare_target_chain(str(fb_path.resolve()), t_chain_id)
    if fb_ch.n_res == 0:
        raise ValueError(f"Target chain {t_chain_id!r} missing in {fb_path}")

    crop_res: list[tuple[int, str, int]] = []
    for r_idx, (rn, rid) in enumerate(zip(fb_ch.resnames, fb_ch.resids)):
        r_int = int(rid)
        if lo <= r_int <= hi:
            crop_res.append((r_idx, str(rn).upper(), r_int))

    # (d) Sequon & range lock
    expected_span = hi - lo + 1
    if len(crop_res) != expected_span or len(t_seq) != len(crop_res):
        raise ValueError(
            f"Cut-scar preflight FAIL (range lock): target_seq len={len(t_seq)} does not match "
            f"target_crop_range ({lo}..{hi}) span={expected_span} (found {len(crop_res)} residues in {fb_path})"
        )

    eff_gly = glycoform if glycoform is not None else cfg_map.get("glycoform")
    g_site = glycan_site_residue
    if g_site is None:
        if cfg_map.get("target_n_pos") is not None:
            g_site = int(cfg_map["target_n_pos"])
        elif cfg_map.get("target_n624_1based") is not None:
            g_site = int(cfg_map["target_n624_1based"])
        else:
            for st in cfg_map.get("states") or ():
                for ent in st.get("chains") or ():
                    if ent.get("type") == "glycan" and ent.get("anchor_res_1based") is not None:
                        g_site = int(ent["anchor_res_1based"])
                        break
    if (eff_gly is not None or glycan_site_residue is not None) and g_site is not None:
        if not (1 <= int(g_site) <= len(t_seq) - 2):
            raise ValueError(f"Cut-scar preflight FAIL (sequon): glycan_site_residue={g_site} out of bounds for len={len(t_seq)}")
        motif = t_seq[int(g_site) - 1 : int(g_site) + 2]
        if not re.fullmatch(r"N[^P][ST]", motif):
            raise ValueError(
                f"Cut-scar preflight FAIL (sequon): position {g_site} has {motif!r}, expected N[^P][ST]"
            )

    # (a) Disulfide closure check across crop boundary
    cys_sg: dict[int, np.ndarray] = {}
    for r_idx, (rn, rid) in enumerate(zip(fb_ch.resnames, fb_ch.resids)):
        if str(rn).upper() == "CYS":
            sg = fb_ch._atom_coord(r_idx, "SG")
            if sg is not None:
                cys_sg[int(rid)] = sg
    for ri, sg_i in cys_sg.items():
        if not (lo <= ri <= hi):
            continue
        for rj, sg_j in cys_sg.items():
            if rj == ri or (lo <= rj <= hi):
                continue
            d_sg = float(np.linalg.norm(sg_i - sg_j))
            if d_sg < 3.0:
                raise ValueError(
                    f"Cut-scar preflight FAIL (disulfide): CYS {ri} inside crop {lo}..{hi} has disulfide partner "
                    f"CYS {rj} (SG-SG={d_sg:.2f} A < 3.0 A) outside crop!"
                )

    # (b) Cut-scar SASA gate (exact Shrake-Rupley over hydrophobic crop residues vs intact full_bare)
    wt_crop_seq = "".join(_CUT_SCAR_AA3_TO_1.get(rn, "X") for _ri, rn, _rid in crop_res)
    full_radii = np.asarray([VDW.get(el.upper(), 1.70) for el in fb_ch.elements], dtype=np.float64)
    crop_atom_mask = np.asarray([lo <= int(fb_ch.resids[int(r)]) <= hi for r in fb_ch.atom_res], dtype=bool)
    crop_xyz = fb_ch.xyz[crop_atom_mask]
    crop_rad = full_radii[crop_atom_mask]

    full_to_crop_atom = np.full((len(fb_ch.xyz),), -1, dtype=np.int64)
    full_to_crop_atom[crop_atom_mask] = np.arange(int(crop_atom_mask.sum()), dtype=np.int64)

    hyd_pos_info: list[tuple[int, int, str, int, np.ndarray, np.ndarray]] = []
    q_full_list: list[int] = []
    q_crop_list: list[int] = []
    for pos0, (r_idx, _rn, rid) in enumerate(crop_res):
        aa_wt = wt_crop_seq[pos0]
        if aa_wt not in HYDROPHOBIC:
            continue
        a_full = fb_ch._res_atom_indices[r_idx]
        if len(a_full) == 0:
            continue
        a_crop = full_to_crop_atom[a_full]
        s0 = len(q_full_list)
        q_full_list.extend(int(x) for x in a_full)
        q_crop_list.extend(int(x) for x in a_crop)
        hyd_pos_info.append((pos0, rid, aa_wt, s0, a_full, np.arange(s0, s0 + len(a_full))))

    sasa_full_q = _subset_atom_sasa_exact(fb_ch.xyz, full_radii, q_full_list)
    sasa_crop_q = _subset_atom_sasa_exact(crop_xyz, crop_rad, q_crop_list)

    unmitigated_delta_hyd = 0.0
    unmitigated_buried_resids: list[int] = []
    mitigated_positions: list[int] = []
    for pos0, rid, aa_wt, _s0, _af, sl in hyd_pos_info:
        sf = float(sasa_full_q[sl].sum())
        sc = float(sasa_crop_q[sl].sum())
        ds = max(0.0, sc - sf)
        aa_tgt = t_seq[pos0]
        is_mitigated = (aa_tgt != aa_wt) and (aa_tgt in _POLAR_MITIGATION_AA)
        if is_mitigated:
            mitigated_positions.append(pos0 + 1)
            continue
        unmitigated_delta_hyd += ds
        max_s = float(MAX_ASA.get(aa_wt, 180.0))
        if ds > 15.0 and (sf / max_s) < 0.20 and (sc / max_s) >= 0.25:
            unmitigated_buried_resids.append(rid)

    if unmitigated_delta_hyd > float(max_delta_hyd_sasa_A2) or len(unmitigated_buried_resids) > int(max_newly_buried_hyd):
        raise ValueError(
            f"Cut-scar preflight FAIL (hydrophobic scar): crop {lo}..{hi} has unmitigated "
            f"delta_hyd_SASA={unmitigated_delta_hyd:.2f} A^2 (max {max_delta_hyd_sasa_A2}) and "
            f"n_newly_exposed_buried_hyd={len(unmitigated_buried_resids)} (max {max_newly_buried_hyd}, "
            f"resids={unmitigated_buried_resids})"
        )

    # (c) W10-05 MSA-mask parity check
    msa_src = target_msa_json if target_msa_json is not None else cfg_map.get("target_msa_json")
    msa_checked = False
    mut_cols_1based = [i + 1 for i in range(len(t_seq)) if t_seq[i] != wt_crop_seq[i]]
    if msa_src is not None:
        if isinstance(msa_src, Mapping):
            payload = msa_src
        else:
            msa_p = Path(str(msa_src))
            if not msa_p.exists():
                raise FileNotFoundError(f"target_msa_json not found: {msa_p}")
            payload = json.loads(msa_p.read_text(encoding="utf-8"))
        prot_m: Mapping[str, Any] = payload
        if "sequences" in payload:
            for entry in payload["sequences"]:
                if isinstance(entry, Mapping) and "protein" in entry:
                    prot_m = entry["protein"]
                    break
        raw_unpaired = str(prot_m.get("unpairedMsa") or "")
        if not raw_unpaired.strip():
            raise ValueError("Cut-scar preflight FAIL (W10-05 MSA): empty unpairedMsa in target_msa_json")
        recs: list[tuple[str, str]] = []
        hdr: str | None = None
        buf: list[str] = []
        for raw_ln in raw_unpaired.splitlines():
            ln = raw_ln.strip()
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
        if not recs:
            raise ValueError("Cut-scar preflight FAIL (W10-05 MSA): 0 A3M records in target_msa_json")

        q_aligned = "".join(c for c in recs[0][1] if not c.islower()).upper()
        if q_aligned != t_seq:
            raise ValueError(
                f"Cut-scar preflight FAIL (W10-05 MSA): query row in target_msa_json (len={len(q_aligned)}) != target_seq (len={len(t_seq)})"
            )
        if mut_cols_1based and len(recs) > 1:
            homologs_aligned = [[c for c in r_seq if not c.islower()] for _h, r_seq in recs[1:]]
            for h_cols in homologs_aligned:
                if len(h_cols) != len(t_seq):
                    raise ValueError(
                        f"Cut-scar preflight FAIL (W10-05 MSA): homolog aligned len {len(h_cols)} != {len(t_seq)}"
                    )
            n_hom = len(homologs_aligned)
            for col1 in mut_cols_1based:
                mask_frac = sum(1 for hc in homologs_aligned if hc[col1 - 1] == "-") / float(n_hom)
                if mask_frac < float(min_msa_mask_fraction):
                    raise ValueError(
                        f"Cut-scar preflight FAIL (W10-05 MSA): mutated scar column {col1} "
                        f"(WT {wt_crop_seq[col1 - 1]}->{t_seq[col1 - 1]}) masked in {mask_frac:.2%} of homologs "
                        f"(< {min_msa_mask_fraction:.0%})!"
                    )
        msa_checked = True

    return {
        "checked": True,
        "crop_range": [lo, hi],
        "target_len": len(t_seq),
        "n_mutated_vs_wt": len(mut_cols_1based),
        "mitigated_positions_1based": mitigated_positions,
        "unmitigated_delta_hyd_sasa_A2": round(unmitigated_delta_hyd, 2),
        "unmitigated_n_newly_buried_hyd": len(unmitigated_buried_resids),
        "msa_checked": msa_checked,
    }

