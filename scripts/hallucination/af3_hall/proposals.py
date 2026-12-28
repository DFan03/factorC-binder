"""Interface/general mutation proposals with configurable banned AA (0 Cys / 0 Pro) & 0 N-X-S/T sequon guards."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .structure import cif_to_pdb

CANONICAL_AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_ALLOWED = "ADEFGHIKLMNQRSTVWY"  # default allowed set (no Cys, no Pro)
FORBIDDEN_AAS: frozenset[str] = frozenset("CP")
SEQUON_LOOKAHEAD_RE = re.compile(r"(?=N[^P][ST])")
MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

# Carbohydrate-binding log-odds bias favoring polar H-bonders, charged anchors, and CH-pi aromatics
_CARB_AA_BIAS: dict[str, float] = {
    "N": 1.2,
    "Q": 1.2,
    "D": 1.1,
    "E": 1.1,
    "S": 1.0,
    "T": 1.0,
    "R": 1.0,
    "K": 0.9,
    "Y": 2.0,
    "W": 2.8,
    "H": 0.5,
    "F": 0.2,
    "A": -1.2,
}

_BG_FREQ: dict[str, float] = {
    "A": 8.25, "C": 1.38, "D": 5.45, "E": 6.75, "F": 3.86,
    "G": 7.07, "H": 2.27, "I": 5.96, "K": 5.84, "L": 9.66,
    "M": 2.42, "N": 4.06, "P": 4.74, "Q": 3.93, "R": 5.53,
    "S": 6.56, "T": 5.34, "V": 6.87, "W": 1.08, "Y": 2.92,
}

# Standard symmetric BLOSUM62 scores over CANONICAL_AAS
_BLOSUM62_ORDER = CANONICAL_AAS
_BLOSUM62_ROWS: dict[str, tuple[int, ...]] = {
    "A": ( 4, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-2,-1,-1,-1, 1, 0, 0,-3,-2),
    "C": ( 0, 9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2),
    "D": (-2,-3, 6, 2,-3,-1,-1,-3,-1,-4,-3, 1,-1, 0,-2, 0,-1,-3,-4,-3),
    "E": (-1,-4, 2, 5,-3,-2, 0,-3, 1,-3,-2, 0,-1, 2, 0, 0,-1,-2,-3,-2),
    "F": (-2,-2,-3,-3, 6,-3,-1, 0,-3, 0, 0,-3,-4,-3,-3,-2,-2,-1, 1, 3),
    "G": ( 0,-3,-1,-2,-3, 6,-2,-4,-2,-4,-3, 0,-2,-2,-2, 0,-2,-3,-2,-3),
    "H": (-2,-3,-1, 0,-1,-2, 8,-3,-1,-3,-2, 1,-2, 0, 0,-1,-2,-3,-2, 2),
    "I": (-1,-1,-3,-3, 0,-4,-3, 4,-3, 2, 1,-3,-3,-3,-3,-2,-1, 3,-3,-1),
    "K": (-1,-3,-1, 1,-3,-2,-1,-3, 5,-2,-1, 0,-1, 1, 2, 0,-1,-2,-3,-2),
    "L": (-1,-1,-4,-3, 0,-4,-3, 2,-2, 4, 2,-3,-3,-2,-2,-2,-1, 1,-2,-1),
    "M": (-1,-1,-3,-2, 0,-3,-2, 1,-1, 2, 5,-2,-2, 0,-1,-1,-1, 1,-1,-1),
    "N": (-2,-3, 1, 0,-3, 0, 1,-3, 0,-3,-2, 6,-2, 0, 0, 1, 0,-3,-4,-2),
    "P": (-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2, 7,-1,-2,-1,-1,-2,-4,-3),
    "Q": (-1,-3, 0, 2,-3,-2, 0,-3, 1,-2, 0, 0,-1, 5, 1, 0,-1,-2,-2,-1),
    "R": (-1,-3,-2, 0,-3,-2, 0,-3, 2,-2,-1, 0,-2, 1, 5,-1,-1,-3,-3,-2),
    "S": ( 1,-1, 0, 0,-2, 0,-1,-2, 0,-2,-1, 1,-1, 0,-1, 4, 1,-2,-3,-2),
    "T": ( 0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1, 0,-1,-1,-1, 1, 5, 0,-2,-2),
    "V": ( 0,-1,-3,-2,-1,-3,-3, 3,-2, 1, 1,-3,-2,-2,-3,-2, 0, 4,-3,-1),
    "W": (-3,-2,-4,-3, 1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11, 2),
    "Y": (-2,-2,-3,-2, 3,-3, 2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1, 2, 7),
}


class ForbiddenSequenceError(AssertionError):
    """Raised when a sequence violates banned amino acids (Cys/Pro) or N-X-S/T sequon rules."""


def cp_count(seq: str) -> int:
    """Count Cys + Pro residues in `seq`."""
    return sum(seq.count(aa) for aa in FORBIDDEN_AAS)


def sequon_count(seq: str) -> int:
    """Count overlapping N-X-S/T (X != P) glycosylation sequons in `seq`."""
    return len(SEQUON_LOOKAHEAD_RE.findall(seq))


def forbidden_positions(
    seq: str,
    *,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
) -> list[int]:
    """Return sorted 0-based indices of residues violating `exclude_aa` or N-X-S/T sequons."""
    s = seq.strip().upper()
    banned = set(str(exclude_aa).upper())
    bad: set[int] = {i for i, ch in enumerate(s) if ch in banned}
    if forbid_sequon:
        for m in SEQUON_LOOKAHEAD_RE.finditer(s):
            st = m.start()
            bad.add(st)
            bad.add(st + 2)
    return sorted(bad)


def allowed_alphabet(exclude_aa: str = "CP") -> str:
    """Return canonical amino acids excluding all characters in `exclude_aa`."""
    banned = set(str(exclude_aa).upper())
    return "".join(a for a in CANONICAL_AAS if a not in banned)


def validate_binder_seq(
    seq: str,
    what: str = "sequence",
    *,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
) -> None:
    """Enforce banned AA (default 0 Cys / 0 Pro) and 0 N-X-S/T sequons on `seq`."""
    s = seq.strip().upper()
    if not s:
        raise ForbiddenSequenceError(f"{what} is empty")
    banned = set(str(exclude_aa).upper())
    bad_banned = [a for a in s if a in banned]
    if bad_banned:
        raise ForbiddenSequenceError(
            f"{what} contains {len(bad_banned)} forbidden residue(s) from {sorted(banned)}: {s}"
        )
    if forbid_sequon:
        n_seq = sequon_count(s)
        if n_seq > 0:
            raise ForbiddenSequenceError(f"{what} contains {n_seq} N-X-S/T sequon(s): {s}")
    bad = set(s) - set(CANONICAL_AAS)
    if bad:
        raise ForbiddenSequenceError(f"{what} contains non-canonical residues {sorted(bad)}")


def is_valid_binder_seq(
    seq: str,
    *,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
) -> bool:
    """Return True iff `seq` passes banned AA and N-X-S/T sequon rules."""
    try:
        validate_binder_seq(seq, exclude_aa=exclude_aa, forbid_sequon=forbid_sequon)
        return True
    except ForbiddenSequenceError:
        return False


def creates_sequon(seq_chars: Sequence[str], pos: int, aa: str) -> bool:
    """Return True if placing `aa` at 0-based `pos` creates an N-X-S/T sequon."""
    n = len(seq_chars)
    lo = max(0, pos - 2)
    hi = min(n, pos + 3)
    window = list(seq_chars[lo:hi])
    window[pos - lo] = aa
    return sequon_count("".join(window)) > 0


def random_sequence(
    length: int,
    rng: np.random.Generator,
    *,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
) -> str:
    """Generate a random sequence of `length` obeying `exclude_aa` and `forbid_sequon`."""
    alpha = allowed_alphabet(exclude_aa)
    probs = np.array([_BG_FREQ[a] for a in alpha], dtype=np.float64)
    probs /= probs.sum()
    buf: list[str] = []
    for pos in range(length):
        cands = [
            a for a in alpha if not (forbid_sequon and creates_sequon(buf + [a], pos, a))
        ]
        if not cands:
            cands = list(alpha)
        p = np.array([_BG_FREQ[a] for a in cands], dtype=np.float64)
        p /= p.sum()
        buf.append(str(rng.choice(cands, p=p)))
    seq = "".join(buf)
    validate_binder_seq(seq, "random sequence", exclude_aa=exclude_aa, forbid_sequon=forbid_sequon)
    return seq


def mutation_count(
    step: int,
    total_steps: int,
    rate: str = "3-1",
    rng: np.random.Generator | None = None,
) -> int:
    """Return number of residues to mutate at `step` (1-based step in 1..total_steps)."""
    r = str(rate).strip()
    if r.startswith("rand:"):
        lo_s, hi_s = r.split(":", 1)[1].split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
        if rng is None:
            return max(1, (lo + hi) // 2)
        return int(rng.integers(min(lo, hi), max(lo, hi) + 1))
    if "-" in r:
        hi_s, lo_s = r.split("-", 1)
        hi, lo = int(hi_s), int(lo_s)
        if total_steps <= 1:
            return hi
        return max(1, int(round(hi + (lo - hi) * (step - 1) / max(1, total_steps - 1))))
    return max(1, int(r))


def select_positions(
    rng: np.random.Generator,
    n_mut: int,
    mutable_positions: Sequence[int],
    seq_len: int,
    p_nonint: float = 0.0,
) -> list[int]:
    """Sample `n_mut` unique 0-based positions from `mutable_positions`."""
    all_pos = np.arange(seq_len, dtype=np.int64)
    pool = np.array(
        sorted({int(i) for i in mutable_positions if 0 <= int(i) < seq_len}),
        dtype=np.int64,
    )
    if len(pool) == 0:
        pool = all_pos
    rest = np.setdiff1d(all_pos, pool)

    k_target = min(int(n_mut), seq_len)
    chosen: list[int] = []
    for _ in range(k_target):
        use_rest = len(rest) > 0 and float(rng.random()) < float(p_nonint)
        src = rest if use_rest else pool
        src = np.setdiff1d(src, chosen)
        if len(src) == 0:
            src = np.setdiff1d(pool, chosen)
        if len(src) == 0:
            src = np.setdiff1d(all_pos, chosen)
        chosen.append(int(rng.choice(src)))
    return sorted(chosen)


def _allowed_candidates(
    seq_chars: list[str],
    pos: int,
    current_aa: str,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
    allow_cur_forbidden: bool = False,
) -> list[str]:
    alpha = allowed_alphabet(exclude_aa)
    out: list[str] = []
    for aa in alpha:
        if aa == current_aa:
            continue
        if forbid_sequon and creates_sequon(seq_chars, pos, aa):
            continue
        out.append(aa)
    if not out and allow_cur_forbidden:
        # Handle edge cases where `pos` sits inside N-X-S/T or is a banned residue in N-P-[ST]
        n = len(seq_chars)
        lo = max(0, pos - 2)
        hi = min(n, pos + 3)
        cur_w = "".join(seq_chars[lo:hi])
        banned = set(str(exclude_aa).upper())
        cur_seq_cnt = sequon_count(cur_w)
        cur_banned_cnt = 1 if current_aa in banned else 0
        if cur_seq_cnt > 0 or cur_banned_cnt > 0:
            scored: list[tuple[int, str]] = []
            for aa in alpha:
                if aa == current_aa:
                    continue
                win = list(seq_chars[lo:hi])
                win[pos - lo] = aa
                new_seq_cnt = sequon_count("".join(win))
                if new_seq_cnt <= cur_seq_cnt + cur_banned_cnt:
                    scored.append((new_seq_cnt, aa))
            if scored:
                best_cnt = min(c for c, _ in scored)
                out = [aa for c, aa in scored if c == best_cnt]
    return out


def _apply_carb_bias_and_wf_cap(
    logits: np.ndarray,
    cands: Sequence[str],
    seq_chars: Sequence[str],
    wf_cap_frac: float = 0.12,
    w_max_count: int | None = None,
) -> np.ndarray:
    """Apply carbohydrate-binding AA log-odds bias, cap W/F fraction, and enforce optional `w_max_count`."""
    biased = np.asarray(logits, dtype=np.float64).copy()
    for idx, aa in enumerate(cands):
        biased[idx] += _CARB_AA_BIAS.get(aa, 0.0)
    probs = np.exp(biased - biased.max())
    wf_frac = (seq_chars.count("W") + seq_chars.count("F")) / max(1, len(seq_chars))
    if wf_frac >= float(wf_cap_frac):
        non_wf_mask = np.array([aa not in ("W", "F") for aa in cands], dtype=bool)
        if non_wf_mask.any():
            probs = np.where(non_wf_mask, probs, 0.0)
    if w_max_count is not None and seq_chars.count("W") >= int(w_max_count):
        non_w_mask = np.array([aa != "W" for aa in cands], dtype=bool)
        if non_w_mask.any():
            probs = np.where(non_w_mask, probs, 0.0)
    return probs


def sample_residue(
    rng: np.random.Generator,
    seq_chars: list[str],
    pos: int,
    method: str = "blosum",
    blosum_temp: float = 1.0,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
    wf_cap_frac: float = 0.12,
    allow_cur_forbidden: bool = False,
    w_max_count: int | None = None,
) -> str:
    """Sample a substitution at `pos` respecting `exclude_aa` and `forbid_sequon`."""
    cur = seq_chars[pos]
    cands = _allowed_candidates(
        seq_chars,
        pos,
        cur,
        exclude_aa=exclude_aa,
        forbid_sequon=forbid_sequon,
        allow_cur_forbidden=allow_cur_forbidden,
    )
    if not cands:
        raise ForbiddenSequenceError(
            f"No valid substitution available at position {pos + 1} (exclude_aa={exclude_aa})"
        )

    m = method.lower()
    if m == "uniform":
        probs = np.ones(len(cands), dtype=np.float64)
    elif m == "frequency_adjusted":
        probs = np.array([_BG_FREQ[a] for a in cands], dtype=np.float64)
    elif m in ("blosum", "blosum62"):
        row = _BLOSUM62_ROWS.get(cur)
        if row is None:
            probs = np.array([_BG_FREQ[a] for a in cands], dtype=np.float64)
        else:
            temp = max(0.05, float(blosum_temp))
            scores = np.array([row[_BLOSUM62_ORDER.index(a)] for a in cands], dtype=np.float64)
            logits = (scores - scores.max()) / temp
            probs = np.exp(logits)
    elif m == "carb_blosum":
        row = _BLOSUM62_ROWS.get(cur)
        temp = max(0.05, float(blosum_temp))
        if row is None:
            logits = np.zeros(len(cands), dtype=np.float64)
        else:
            scores = np.array([row[_BLOSUM62_ORDER.index(a)] for a in cands], dtype=np.float64)
            logits = (scores - scores.max()) / temp
        probs = _apply_carb_bias_and_wf_cap(
            logits, cands, seq_chars, wf_cap_frac=wf_cap_frac, w_max_count=w_max_count
        )
    else:
        raise ValueError(f"Unknown mutation_method {method!r}")

    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        probs = np.ones(len(cands), dtype=np.float64) / len(cands)
    else:
        probs = probs / total
    return str(rng.choice(cands, p=probs))


class MPNNSampler:
    """ProteinMPNN conditional sampler on CPU fixing non-selected positions and omitting banned AAs."""

    def __init__(
        self,
        mpnn_dir: str | Path,
        weights: str = "proteinmpnn_v_48_020",
        temperature: float = 0.3,
        threads: int = 4,
        exclude_aa: str = "CP",
    ) -> None:
        import torch

        torch.set_num_threads(threads)
        mpnn_path = str(mpnn_dir)
        if mpnn_path not in sys.path:
            sys.path.insert(0, mpnn_path)
        import protein_mpnn_utils as U  # type: ignore[import-not-found]

        self.torch = torch
        self.U = U
        self.temp = float(temperature)
        weight_candidates = [
            Path(mpnn_path) / "vanilla_model_weights" / f"{weights}.pt",
            Path(weights),
        ]
        ck_path = next((p for p in weight_candidates if p.exists()), weight_candidates[0])
        ck = torch.load(str(ck_path), map_location="cpu")
        self.model = U.ProteinMPNN(
            ca_only=False,
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            augment_eps=0.0,
            k_neighbors=ck["num_edges"],
        )
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.eval()
        banned = set(str(exclude_aa).upper()) | {"X"}
        self.omit = np.array([a in banned for a in MPNN_ALPHABET], dtype=np.float32)

    def sample(
        self,
        struct_path: str | Path,
        positions: Sequence[int],
        binder_seq: str,
        seed: int,
        tmp_dir: str | Path = "<DATA_ROOT>/tmp",
        design_chain: str = "B",
        fixed_chains: Sequence[str] = ("A",),
    ) -> str:
        """Sample residues at 0-based `positions` given complex structure (converting CIF->PDB in `tmp_dir`)."""
        torch, U = self.torch, self.U
        torch.manual_seed(int(seed))
        src = Path(struct_path)
        pdb_path = src
        cleanup_pdb = False
        if src.suffix.lower() in (".cif", ".mmcif"):
            Path(tmp_dir).mkdir(parents=True, exist_ok=True)
            pdb_path = Path(tmp_dir) / f"mpnn_{os.getpid()}_{seed}.pdb"
            cif_to_pdb(src, pdb_path)
            cleanup_pdb = True
        try:
            prot = U.StructureDatasetPDB(U.parse_PDB(str(pdb_path)), truncate=None, max_length=2000)[0]
            name = prot["name"]
            pos_set = set(int(p) for p in positions)
            fixed = [i + 1 for i in range(len(binder_seq)) if i not in pos_set]
            chain_id_dict = {name: ([design_chain], list(fixed_chains))}
            fixed_dict = {name: {**{fc: [] for fc in fixed_chains}, design_chain: fixed}}
            (
                X, S, mask, _, chain_M, chain_enc, _, _, _, _, chain_M_pos,
                omit_mask, res_idx, _, _, pssm_coef, pssm_bias, pssm_lo, bias_res, _
            ) = U.tied_featurize([prot], "cpu", chain_id_dict, fixed_dict, None, None, None, None, ca_only=False)
            with torch.no_grad():
                out = self.model.sample(
                    X, torch.randn(chain_M.shape), S, chain_M, chain_enc, res_idx,
                    mask=mask, temperature=self.temp, omit_AAs_np=self.omit,
                    bias_AAs_np=np.zeros(len(MPNN_ALPHABET)), chain_M_pos=chain_M_pos,
                    omit_AA_mask=omit_mask, pssm_coef=pssm_coef, pssm_bias=pssm_bias,
                    pssm_multi=0.0, pssm_log_odds_flag=False,
                    pssm_log_odds_mask=(pssm_lo > 0.0).float(), pssm_bias_flag=False,
                    bias_by_res=bias_res,
                )
            seq_idx = out["S"][0][chain_M[0] > 0].tolist()
            seq = "".join(MPNN_ALPHABET[i] for i in seq_idx)
            if len(seq) != len(binder_seq):
                raise ValueError(f"MPNN output len {len(seq)} != seq len {len(binder_seq)}")
            return seq
        finally:
            if cleanup_pdb and pdb_path.exists():
                pdb_path.unlink(missing_ok=True)


class LigandMPNNBiasedSampler:
    """Subprocess LigandMPNN logit sampler (preserving sugar HETATM context) with carb bias & caching.

    Runs `LigandMPNN/run.py --save_stats 1` inside `mpnn_python` (`envs/mpnn`) and exports
    pure-NumPy `.npz`/`.json` logits so `envs/af3` never imports `torch`. Falls back cleanly to
    `carb_blosum` whenever LigandMPNN assets or structures are unavailable.
    """

    def __init__(
        self,
        mpnn_dir: str | Path = "<DATA_ROOT>/pd/tools/LigandMPNN",
        checkpoint: str | Path = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt",
        mpnn_python: str | Path = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python",
        temperature: float = 0.3,
        exclude_aa: str = "CP",
        refresh_interval: int = 5,
        wf_cap_frac: float = 0.12,
        w_max_count: int | None = None,
        tmp_dir: str | Path = "<DATA_ROOT>/tmp",
    ) -> None:
        self.mpnn_dir = Path(mpnn_dir)
        self.checkpoint = Path(checkpoint)
        self.mpnn_python = Path(mpnn_python)
        self.temperature = float(temperature)
        self.exclude_aa = str(exclude_aa)
        self.refresh_interval = max(1, int(refresh_interval))
        self.wf_cap_frac = float(wf_cap_frac)
        self.w_max_count = None if w_max_count is None else int(w_max_count)
        self.tmp_dir = Path(tmp_dir)
        self._cache: dict[tuple[str, int, str], np.ndarray] = {}
        self.last_source: str | None = None

    def is_available(self) -> bool:
        return (
            self.mpnn_python.exists()
            and (self.mpnn_dir / "run.py").exists()
            and self.checkpoint.exists()
        )

    def get_log_probs(
        self,
        struct_path: str | Path | None,
        binder_len: int,
        step: int,
        seed: int,
        design_chain: str = "B",
        tmp_dir: str | Path | None = None,
    ) -> np.ndarray | None:
        if struct_path is None or binder_len <= 0:
            return None
        src = Path(struct_path)
        if not src.exists() or not self.is_available():
            return None

        bucket = int(step) // self.refresh_interval
        cache_key = (str(src), bucket, str(design_chain))
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            if cached.shape == (binder_len, len(MPNN_ALPHABET)):
                return cached

        work_root = Path(tmp_dir) if tmp_dir is not None else self.tmp_dir
        work_dir = work_root / f"lmpnn_{os.getpid()}_{int(seed)}_{bucket}"
        out_folder = work_dir / "mpnn_out"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_folder.mkdir(parents=True, exist_ok=True)
        pdb_path = work_dir / f"{src.stem}.pdb"
        try:
            if src.suffix.lower() in (".cif", ".mmcif"):
                cif_to_pdb(src, pdb_path)
            else:
                shutil.copyfile(src, pdb_path)

            driver = (
                "import json, pathlib, subprocess, sys, numpy as np, torch\n"
                "run_py, pdb_p, out_d, ckpt, ch, omit_aa, temp, seed = sys.argv[1:9]\n"
                "cmd = [sys.executable, run_py, '--model_type', 'ligand_mpnn', "
                "'--checkpoint_ligand_mpnn', ckpt, '--pdb_path', pdb_p, '--out_folder', out_d, "
                "'--chains_to_design', ch, '--omit_AA', omit_aa, "
                "'--ligand_mpnn_use_atom_context', '1', '--save_stats', '1', "
                "'--batch_size', '1', '--number_of_batches', '1', "
                "'--temperature', temp, '--seed', seed]\n"
                "subprocess.run(cmd, check=True)\n"
                "stem = pathlib.Path(pdb_p).stem\n"
                "pt_path = pathlib.Path(out_d) / 'stats' / f'{stem}.pt'\n"
                "d = torch.load(str(pt_path), map_location='cpu', weights_only=False)\n"
                "cm = d['chain_mask'].numpy().astype(bool)\n"
                "lp = d['log_probs'].numpy()[:, cm, :].mean(axis=0)\n"
                "np.savez(pathlib.Path(out_d) / 'logits.npz', log_probs=lp, chain_mask=cm)\n"
                "pathlib.Path(out_d, 'logits.json').write_text("
                "json.dumps({'shape': list(lp.shape), 'alphabet': 'ACDEFGHIKLMNPQRSTVWYX'}), "
                "encoding='utf-8')\n"
            )
            cmd = [
                str(self.mpnn_python),
                "-c",
                driver,
                str(self.mpnn_dir / "run.py"),
                str(pdb_path),
                str(out_folder),
                str(self.checkpoint),
                str(design_chain),
                str(self.exclude_aa or "CP"),
                str(self.temperature),
                str(int(seed)),
            ]
            cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                cwd=str(self.mpnn_dir),
                env=cpu_env,
            )
            npz_path = out_folder / "logits.npz"
            json_path = out_folder / "logits.json"
            if npz_path.exists():
                with np.load(npz_path) as data:
                    lp = np.asarray(data["log_probs"], dtype=np.float64)
            elif json_path.exists():
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                lp = np.asarray(payload["log_probs"], dtype=np.float64)
            else:
                return None

            if lp.ndim != 2 or lp.shape[0] != binder_len or lp.shape[1] != len(MPNN_ALPHABET):
                return None
            self._cache[cache_key] = lp
            return lp
        except (OSError, subprocess.SubprocessError, KeyError, ValueError):
            return None
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def sample_position(
        self,
        rng: np.random.Generator,
        seq_chars: list[str],
        pos: int,
        *,
        struct_path: str | Path | None,
        step: int = 0,
        seed: int = 0,
        design_chain: str = "B",
        exclude_aa: str | None = None,
        forbid_sequon: bool = True,
        tmp_dir: str | Path | None = None,
        blosum_temp: float = 1.0,
        allow_cur_forbidden: bool = False,
    ) -> tuple[str, str]:
        """Sample one amino acid at 0-based `pos` using LigandMPNN logits + carb bias, or fallback."""
        if not seq_chars:
            raise ValueError("seq_chars must not be empty")
        if not (0 <= int(pos) < len(seq_chars)):
            raise IndexError(f"Position {pos} out of range for sequence length {len(seq_chars)}")
        ex_aa = self.exclude_aa if exclude_aa is None else str(exclude_aa)
        lp = self.get_log_probs(
            struct_path,
            len(seq_chars),
            step=step,
            seed=seed,
            design_chain=design_chain,
            tmp_dir=tmp_dir,
        )
        if lp is None:
            aa = sample_residue(
                rng,
                seq_chars,
                pos,
                method="carb_blosum",
                blosum_temp=blosum_temp,
                exclude_aa=ex_aa,
                forbid_sequon=forbid_sequon,
                wf_cap_frac=self.wf_cap_frac,
                allow_cur_forbidden=allow_cur_forbidden,
                w_max_count=self.w_max_count,
            )
            self.last_source = "carb_blosum_fallback"
            return aa, "carb_blosum"

        cur = seq_chars[pos]
        cands = _allowed_candidates(
            seq_chars,
            pos,
            cur,
            exclude_aa=ex_aa,
            forbid_sequon=forbid_sequon,
            allow_cur_forbidden=allow_cur_forbidden,
        )
        if not cands:
            raise ForbiddenSequenceError(
                f"No valid substitution available at position {pos + 1} (exclude_aa={ex_aa})"
            )
        temp = max(0.05, self.temperature)
        logits = np.array(
            [float(lp[pos, MPNN_ALPHABET.index(a)]) / temp for a in cands],
            dtype=np.float64,
        )
        probs = _apply_carb_bias_and_wf_cap(
            logits, cands, seq_chars, wf_cap_frac=self.wf_cap_frac, w_max_count=self.w_max_count
        )
        total = float(probs.sum())
        if total <= 0.0 or not np.isfinite(total):
            probs = np.ones(len(cands), dtype=np.float64) / len(cands)
        else:
            probs = probs / total
        self.last_source = "ligand_mpnn_biased"
        return str(rng.choice(cands, p=probs)), "ligand_mpnn_biased"


def mutation_string(old: str, new: str) -> str:
    """Return 1-based comma-separated mutation string (e.g. 'A12K,S15E')."""
    return ",".join(f"{a}{i + 1}{b}" for i, (a, b) in enumerate(zip(old, new)) if a != b) or "none"


def propose_mutant(
    rng: np.random.Generator,
    cur_seq: str,
    mutable_positions: Sequence[int],
    n_mut: int,
    method: str = "blosum",
    blosum_temp: float = 1.0,
    p_nonint: float = 0.0,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
    mpnn: Any | None = None,
    struct_path: str | Path | None = None,
    tmp_dir: str | Path = "<DATA_ROOT>/tmp",
    seed: int = 0,
    design_chain: str = "B",
    fixed_chains: Sequence[str] = ("A",),
    allow_cur_forbidden: bool = False,
    wf_cap_frac: float = 0.12,
    w_max_count: int | None = None,
    step: int = 0,
) -> dict[str, Any]:
    """Propose a mutant in `mutable_positions` (purging forbidden `C/P`/sequons first if allowed)."""
    if allow_cur_forbidden:
        validate_binder_seq(cur_seq, "current sequence", exclude_aa="", forbid_sequon=False)
        viol = forbidden_positions(cur_seq, exclude_aa=exclude_aa, forbid_sequon=forbid_sequon)
    else:
        validate_binder_seq(
            cur_seq, "current sequence", exclude_aa=exclude_aa, forbid_sequon=forbid_sequon
        )
        viol = []

    k_target = min(max(1, int(n_mut)), len(cur_seq))
    if viol:
        mut_set = set(int(i) for i in mutable_positions if 0 <= int(i) < len(cur_seq))
        viol_mut = [i for i in viol if i in mut_set]
        viol_nonmut = [i for i in viol if i not in mut_set]
        ordered_viol: list[int] = []
        if viol_mut:
            ordered_viol.extend(int(x) for x in rng.permutation(viol_mut))
        if viol_nonmut:
            ordered_viol.extend(int(x) for x in rng.permutation(viol_nonmut))
        chosen_viol = ordered_viol[:k_target]
        rem_n = k_target - len(chosen_viol)
        if rem_n > 0:
            chosen_set = set(chosen_viol)
            rem_mut = [i for i in mutable_positions if int(i) not in chosen_set]
            if rem_mut:
                rem_pos = select_positions(rng, rem_n, rem_mut, len(cur_seq), p_nonint=p_nonint)
            else:
                avail = [i for i in range(len(cur_seq)) if i not in chosen_set]
                rem_pos = select_positions(rng, rem_n, avail, len(cur_seq), p_nonint=0.0)
            pos = sorted((set(chosen_viol) | set(rem_pos)))[:k_target]
        else:
            pos = sorted(chosen_viol)
    else:
        pos = select_positions(rng, k_target, mutable_positions, len(cur_seq), p_nonint=p_nonint)

    used_method = method
    alpha = allowed_alphabet(exclude_aa)

    if method == "mpnn" and mpnn is not None and struct_path is not None:
        sampled = mpnn.sample(
            struct_path, pos, cur_seq, seed=seed, tmp_dir=tmp_dir,
            design_chain=design_chain, fixed_chains=fixed_chains,
        )
        buf = list(cur_seq)
        changed = False
        for i in pos:
            aa = sampled[i]
            if aa != cur_seq[i] and aa in alpha and not (forbid_sequon and creates_sequon(buf, i, aa)):
                buf[i] = aa
                changed = True
        if changed:
            new_seq = "".join(buf)
            if not allow_cur_forbidden or not viol:
                validate_binder_seq(
                    new_seq, "mpnn proposal", exclude_aa=exclude_aa, forbid_sequon=forbid_sequon
                )
            else:
                validate_binder_seq(new_seq, "mpnn proposal", exclude_aa="", forbid_sequon=False)
            return {
                "seq": new_seq,
                "muts": mutation_string(cur_seq, new_seq),
                "method": "mpnn",
                "positions": pos,
            }
        used_method = "blosum"

    if str(used_method).lower() == "ligand_mpnn_biased":
        sampler = mpnn if hasattr(mpnn, "sample_position") else LigandMPNNBiasedSampler(
            exclude_aa=exclude_aa,
            wf_cap_frac=wf_cap_frac,
            w_max_count=w_max_count,
            tmp_dir=tmp_dir,
        )
        buf = list(cur_seq)
        methods_used: list[str] = []
        for i in pos:
            aa, m_used = sampler.sample_position(
                rng,
                buf,
                i,
                struct_path=struct_path,
                step=step,
                seed=seed,
                design_chain=design_chain,
                exclude_aa=exclude_aa,
                forbid_sequon=forbid_sequon,
                tmp_dir=tmp_dir,
                blosum_temp=blosum_temp,
                allow_cur_forbidden=allow_cur_forbidden,
            )
            buf[i] = aa
            methods_used.append(m_used)
        new_seq = "".join(buf)
        if not allow_cur_forbidden or not viol:
            validate_binder_seq(
                new_seq, "proposed sequence", exclude_aa=exclude_aa, forbid_sequon=forbid_sequon
            )
        else:
            validate_binder_seq(new_seq, "proposed sequence", exclude_aa="", forbid_sequon=False)
        final_method = "ligand_mpnn_biased" if "ligand_mpnn_biased" in methods_used else "carb_blosum"
        source = getattr(sampler, "last_source", None) or (
            "ligand_mpnn_biased" if final_method == "ligand_mpnn_biased" else "carb_blosum_fallback"
        )
        return {
            "seq": new_seq,
            "muts": mutation_string(cur_seq, new_seq),
            "method": final_method,
            "source": source,
            "positions": pos,
        }

    fallback_method = "blosum" if used_method == "mpnn" else used_method
    buf = list(cur_seq)
    for i in pos:
        buf[i] = sample_residue(
            rng, buf, i, method=fallback_method, blosum_temp=blosum_temp,
            exclude_aa=exclude_aa, forbid_sequon=forbid_sequon,
            wf_cap_frac=wf_cap_frac, allow_cur_forbidden=allow_cur_forbidden,
            w_max_count=w_max_count,
        )
    new_seq = "".join(buf)
    if not allow_cur_forbidden or not viol:
        validate_binder_seq(
            new_seq, "proposed sequence", exclude_aa=exclude_aa, forbid_sequon=forbid_sequon
        )
    else:
        validate_binder_seq(new_seq, "proposed sequence", exclude_aa="", forbid_sequon=False)
    return {
        "seq": new_seq,
        "muts": mutation_string(cur_seq, new_seq),
        "method": fallback_method,
        "positions": pos,
    }


def _sanitize_projected_seq(
    cur_seq: str,
    raw_seq: str,
    fixed_positions: Sequence[int],
    rng: np.random.Generator,
    *,
    exclude_aa: str = "CP",
    forbid_sequon: bool = True,
) -> str:
    """Restore locked `fixed_positions` and repair any C/P/N-X-S/T sequons only on mutable non-interface sites."""
    if len(raw_seq) != len(cur_seq):
        raise ValueError(f"Projected sequence len {len(raw_seq)} != cur_seq len {len(cur_seq)}")
    fixed_set = {int(i) for i in fixed_positions if 0 <= int(i) < len(cur_seq)}
    alpha = set(allowed_alphabet(exclude_aa))
    buf = list(raw_seq.strip().upper())
    for i in range(len(buf)):
        if i in fixed_set:
            buf[i] = cur_seq[i]
        elif buf[i] not in alpha:
            buf[i] = cur_seq[i] if cur_seq[i] in alpha else sample_residue(
                rng, buf, i, method="frequency_adjusted", exclude_aa=exclude_aa, forbid_sequon=False
            )

    if forbid_sequon:
        for _ in range(len(buf) * 2):
            s = "".join(buf)
            m = SEQUON_LOOKAHEAD_RE.search(s)
            if m is None:
                break
            st = m.start()
            # Prefer mutating non-fixed positions among (st, st+2, st+1)
            repaired = False
            for cand_pos in (st + 2, st, st + 1):
                if cand_pos in fixed_set:
                    continue
                cands = _allowed_candidates(
                    buf, cand_pos, buf[cand_pos], exclude_aa=exclude_aa, forbid_sequon=True
                )
                if cands:
                    buf[cand_pos] = str(rng.choice(cands))
                    repaired = True
                    break
            if not repaired:
                # Revert the whole sequon window to cur_seq if boundary is pinned by fixed positions
                for cand_pos in (st, st + 1, st + 2):
                    if cand_pos not in fixed_set:
                        buf[cand_pos] = cur_seq[cand_pos]
                break

    final_seq = "".join(buf)
    validate_binder_seq(
        final_seq, "mpnn_projected sequence", exclude_aa=exclude_aa, forbid_sequon=forbid_sequon
    )
    return final_seq


def _blosum62_score(aa_from: str, aa_to: str) -> int:
    row = _BLOSUM62_ROWS.get(aa_from)
    if row is None or aa_to not in _BLOSUM62_ORDER:
        return -4
    return int(row[_BLOSUM62_ORDER.index(aa_to)])


class NonInterfaceMPNNProjector:
    """Periodic SolubleMPNN / LigandMPNN distal-surface projector enforcing 0 Cys / 0 Pro / 0 sequon & <= max_mutations.

    Locks all interface, proximal (`<= distal_cutoff`, default `8.0 Å` from glycan & target), and buried
    (`rASA < surface_min_rasa`, default `0.35`) residues, and enforces a defensive hard cap (`max_mutations`,
    default `4`) selecting the lowest-perturbation / most solvent-exposed distal surface moves.
    """

    def __init__(
        self,
        *,
        model_type: str = "soluble_mpnn",
        mpnn_dir: str | Path = "<DATA_ROOT>/pd/tools/LigandMPNN",
        checkpoint: str | Path | None = None,
        mpnn_python: str | Path = "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python",
        temperature: float = 0.1,
        exclude_aa: str = "CP",
        tmp_dir: str | Path = "<DATA_ROOT>/tmp",
        max_mutations: int = 4,
        surface_min_rasa: float = 0.35,
        distal_cutoff: float = 8.0,
    ) -> None:
        self.model_type = str(model_type).strip().lower()
        self.mpnn_dir = Path(mpnn_dir)
        if checkpoint is None:
            if self.model_type == "ligand_mpnn":
                checkpoint = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt"
            else:
                checkpoint = "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt"
        self.checkpoint = Path(checkpoint)
        self.mpnn_python = Path(mpnn_python)
        self.temperature = float(temperature)
        self.exclude_aa = str(exclude_aa)
        self.tmp_dir = Path(tmp_dir)
        self.max_mutations = max(1, int(max_mutations))
        self.surface_min_rasa = float(surface_min_rasa)
        self.distal_cutoff = float(distal_cutoff)
        self.last_source: str | None = None

    def is_available(self) -> bool:
        return (
            self.mpnn_python.exists()
            and (self.mpnn_dir / "run.py").exists()
            and self.checkpoint.exists()
        )

    def project(
        self,
        struct_path: str | Path | None,
        cur_seq: str,
        fixed_positions: Sequence[int],
        *,
        seed: int = 0,
        design_chain: str = "B",
        exclude_aa: str | None = None,
        forbid_sequon: bool = True,
        tmp_dir: str | Path | None = None,
        max_mutations: int | None = None,
        surface_min_rasa: float | None = None,
        distal_cutoff: float | None = None,
    ) -> dict[str, Any] | None:
        """Project distal solvent-exposed surface residues onto MPNN manifold, capped at `<= max_mutations`."""
        if struct_path is None or not cur_seq:
            return None
        src = Path(struct_path)
        if not src.exists() or not self.is_available():
            return None

        ex_aa = self.exclude_aa if exclude_aa is None else str(exclude_aa)
        max_mut = self.max_mutations if max_mutations is None else max(1, int(max_mutations))
        min_rasa = self.surface_min_rasa if surface_min_rasa is None else float(surface_min_rasa)
        dist_cut = self.distal_cutoff if distal_cutoff is None else float(distal_cutoff)

        fixed_set_raw = {int(i) for i in fixed_positions if 0 <= int(i) < len(cur_seq)}
        rasa_vals = np.ones(len(cur_seq), dtype=np.float64)
        min_dist_other = np.full(len(cur_seq), 99.9, dtype=np.float64)

        # Restrict mutable set to distal solvent-exposed surface residues (rASA >= min_rasa & > dist_cut from glycan/target)
        if min_rasa > 0.0 or dist_cut > 0.0:
            try:
                from .config import AA3_TO_1
                from .solubility import residue_rel_sasa
                from .structure import load_structure

                cx = load_structure(src, target_chain="A", binder_chain=design_chain)
                b_chain = cx.all_chains.get(design_chain, cx.binder)
                if b_chain.n_res == len(cur_seq) and len(b_chain.xyz) > 0:
                    _, rasa_vals = residue_rel_sasa(b_chain, AA3_TO_1)
                    other_parts = [
                        ch.xyz
                        for cid, ch in cx.all_chains.items()
                        if cid != design_chain and len(ch.xyz) > 0
                    ]
                    other_xyz = np.vstack(other_parts) if other_parts else np.zeros((0, 3), dtype=np.float64)
                    for r_idx in range(len(cur_seq)):
                        if min_rasa > 0.0 and float(rasa_vals[r_idx]) < min_rasa:
                            fixed_set_raw.add(r_idx)
                        if dist_cut > 0.0 and len(other_xyz) > 0:
                            a_idxs = b_chain._res_atom_indices[r_idx]
                            if len(a_idxs) > 0:
                                r_xyz = b_chain.xyz[a_idxs]
                                d_min = float(
                                    np.min(np.linalg.norm(r_xyz[:, None, :] - other_xyz[None, :, :], axis=-1))
                                )
                                min_dist_other[r_idx] = d_min
                                if d_min <= dist_cut:
                                    fixed_set_raw.add(r_idx)
            except (OSError, ValueError):
                pass

        fixed_set = sorted(fixed_set_raw)
        non_fixed = [i for i in range(len(cur_seq)) if i not in fixed_set_raw]
        if not non_fixed:
            return None

        work_root = Path(tmp_dir) if tmp_dir is not None else self.tmp_dir
        work_dir = work_root / f"mpnn_proj_{os.getpid()}_{int(seed)}"
        out_folder = work_dir / "out"
        work_dir.mkdir(parents=True, exist_ok=True)
        out_folder.mkdir(parents=True, exist_ok=True)
        pdb_path = work_dir / f"{src.stem}.pdb"
        try:
            if src.suffix.lower() in (".cif", ".mmcif"):
                cif_to_pdb(src, pdb_path)
            else:
                shutil.copyfile(src, pdb_path)

            fixed_res_arg = " ".join(f"{design_chain}{i + 1}" for i in fixed_set)
            mtype = "ligand_mpnn" if self.model_type == "ligand_mpnn" else "soluble_mpnn"
            ckpt_flag = "--checkpoint_ligand_mpnn" if mtype == "ligand_mpnn" else "--checkpoint_soluble_mpnn"
            cmd = [
                str(self.mpnn_python),
                str(self.mpnn_dir / "run.py"),
                "--model_type",
                mtype,
                ckpt_flag,
                str(self.checkpoint),
                "--pdb_path",
                str(pdb_path),
                "--out_folder",
                str(out_folder),
                "--chains_to_design",
                str(design_chain),
                "--omit_AA",
                str(ex_aa or "CP"),
                "--batch_size",
                "1",
                "--number_of_batches",
                "1",
                "--temperature",
                str(self.temperature),
                "--seed",
                str(int(seed)),
            ]
            if fixed_res_arg:
                cmd.extend(["--fixed_residues", fixed_res_arg])
            if mtype == "ligand_mpnn":
                cmd.extend(["--ligand_mpnn_use_atom_context", "1"])

            cpu_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                cwd=str(self.mpnn_dir),
                env=cpu_env,
            )
            fa_files = sorted((out_folder / "seqs").glob("*.fa"))
            if not fa_files:
                return None
            seqs_parsed: list[str] = []
            for ln in fa_files[0].read_text(encoding="utf-8").splitlines():
                s = ln.strip()
                if s and not s.startswith(">"):
                    seqs_parsed.append(s)
            if len(seqs_parsed) < 2:
                return None
            raw_line = seqs_parsed[1]
            # Multi-chain LigandMPNN FASTA separates chains by ':'
            cand_raw = raw_line.split(":")[0] if ":" in raw_line else raw_line
            if len(cand_raw) != len(cur_seq):
                for part in raw_line.split(":"):
                    if len(part) == len(cur_seq):
                        cand_raw = part
                        break
            if len(cand_raw) != len(cur_seq):
                return None

            rng = np.random.default_rng(int(seed) + 7919)
            proj_seq = _sanitize_projected_seq(
                cur_seq,
                cand_raw,
                fixed_set,
                rng,
                exclude_aa=ex_aa,
                forbid_sequon=forbid_sequon,
            )
            changed = [i for i in non_fixed if proj_seq[i] != cur_seq[i]]
            if len(changed) > max_mut:
                changed.sort(
                    key=lambda i: (
                        _blosum62_score(cur_seq[i], proj_seq[i]),
                        float(rasa_vals[i]),
                        float(min_dist_other[i]),
                        -i,
                    ),
                    reverse=True,
                )
                keep_set = set(changed[:max_mut])
                capped_chars = [proj_seq[i] if i in keep_set else cur_seq[i] for i in range(len(cur_seq))]
                capped_fixed = sorted(set(range(len(cur_seq))) - keep_set)
                proj_seq = _sanitize_projected_seq(
                    cur_seq,
                    "".join(capped_chars),
                    capped_fixed,
                    rng,
                    exclude_aa=ex_aa,
                    forbid_sequon=forbid_sequon,
                )
            self.last_source = f"{mtype}_project"
            return {
                "seq": proj_seq,
                "muts": mutation_string(cur_seq, proj_seq),
                "method": "mpnn_project",
                "source": self.last_source,
                "fixed_positions": fixed_set,
                "positions": [i for i in non_fixed if proj_seq[i] != cur_seq[i]],
            }
        except (OSError, subprocess.SubprocessError, ValueError, ForbiddenSequenceError):
            return None
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
