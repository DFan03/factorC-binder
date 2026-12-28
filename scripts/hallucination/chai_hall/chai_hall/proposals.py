"""Mutation proposals: interface-focused position selection, frozen-core masking, LigandMPNN/ProteinMPNN,
random sampling, and strict 0 Cys / 0 Pro / 0 N-X-S/T sequon enforcement."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from . import seqtools
from .config import parse_positions_1based
from .seqtools import (
    AA_ALLOWED,
    ForbiddenResidueError,
    apply_mutations,
    assert_hygiene,
    cp_count,
    mutation_string,
    sample_residue,
    sequon_count,
)

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


def resolve_mutable_mask(
    length: int,
    interface_idx=None,
    mutable_positions=None,
    fixed_positions=None,
    freeze_core: bool = False,
) -> list[int]:
    """Return sorted 0-based mutable binder positions.

    Priority:
      1. Explicit `mutable_positions` (0-based iterable or 1-based spec if parsed via parse_positions_1based)
      2. If `freeze_core=True` and `interface_idx` is non-empty -> strictly `interface_idx`
      3. Otherwise -> full sequence `0..length-1` (general AFhall de novo hallucination)
    Any `fixed_positions` are subtracted last.
    """
    if mutable_positions is not None:
        if isinstance(mutable_positions, str):
            base = parse_positions_1based(mutable_positions) or []
        else:
            # If passed as list of ints from config, check caller convention via helper;
            # callers passing already-0-based ints should use `mutable_positions_0based`.
            base = [int(i) for i in mutable_positions]
        pool = sorted({i for i in base if 0 <= i < length})
    elif freeze_core and interface_idx is not None and len(interface_idx) > 0:
        pool = sorted({int(i) for i in interface_idx if 0 <= int(i) < length})
    else:
        pool = list(range(length))

    if fixed_positions:
        fixed_set = {int(i) for i in fixed_positions}
        pool = [i for i in pool if i not in fixed_set]
    return pool


def select_positions(
    rng,
    n_mut,
    length,
    interface_idx,
    plddt_res=None,
    method="interface",
    p_nonint=0.1,
    quantile=0.5,
    mutable_mask=None,
    freeze_core=False,
):
    """0-based positions to mutate. Respects `mutable_mask` and `freeze_core` strictly when set."""
    if mutable_mask is not None:
        allowed = np.array(sorted({int(i) for i in mutable_mask if 0 <= int(i) < length}), dtype=int)
        if len(allowed) == 0:
            return []
        if method == "interface_plddt" and plddt_res is not None and len(plddt_res) == length:
            n_keep = max(min(n_mut, len(allowed)), int(round(len(allowed) * quantile)))
            allowed = allowed[np.argsort(np.array(plddt_res)[allowed])[:n_keep]]
        k = min(n_mut, len(allowed))
        return sorted(int(i) for i in rng.choice(allowed, size=k, replace=False))

    if freeze_core and interface_idx is not None and len(interface_idx) > 0:
        pool = np.array(sorted({int(i) for i in interface_idx if 0 <= int(i) < length}), dtype=int)
        if method == "interface_plddt" and plddt_res is not None and len(plddt_res) == length:
            n_keep = max(min(n_mut, len(pool)), int(round(len(pool) * quantile)))
            pool = pool[np.argsort(np.array(plddt_res)[pool])[:n_keep]]
        k = min(n_mut, len(pool))
        return sorted(int(i) for i in rng.choice(pool, size=k, replace=False))

    allpos = np.arange(length)
    n_mut = min(n_mut, length)
    if method == "random" or interface_idx is None or len(interface_idx) == 0:
        return sorted(int(i) for i in rng.choice(allpos, size=n_mut, replace=False))
    pool = np.array(sorted({int(i) for i in interface_idx if 0 <= int(i) < length}), dtype=int)
    if len(pool) == 0:
        return sorted(int(i) for i in rng.choice(allpos, size=n_mut, replace=False))
    if method == "interface_plddt" and plddt_res is not None and len(plddt_res) == length:
        n_keep = max(min(n_mut, len(pool)), int(round(len(pool) * quantile)))
        pool = pool[np.argsort(np.array(plddt_res)[pool])[:n_keep]]
    elif method not in ("interface", "interface_plddt"):
        raise ValueError(f"unknown select_positions {method}")
    rest = np.setdiff1d(allpos, pool)
    chosen = []
    for _ in range(n_mut):
        use_rest = len(rest) > 0 and rng.random() < p_nonint
        src = rest if use_rest else pool
        src = np.setdiff1d(src, chosen)
        if len(src) == 0:
            src = np.setdiff1d(allpos, chosen)
        chosen.append(int(rng.choice(src)))
    return sorted(chosen)


class MPNNSampler:
    """ProteinMPNN (vanilla weights) conditional sampling of selected binder positions given the current predicted complex.
    Target chain A and all non-selected binder residues are fixed; Cys and Pro are omitted from sampling. Runs on CPU in the driver."""

    def __init__(self, mpnn_dir, weights="v_48_020", temperature=0.2, threads=4):
        import torch

        torch.set_num_threads(threads)
        sys.path.insert(0, mpnn_dir)
        import protein_mpnn_utils as U

        self.torch, self.U, self.temp = torch, U, temperature
        ck = torch.load(os.path.join(mpnn_dir, "vanilla_model_weights", f"{weights}.pt"), map_location="cpu")
        self.model = U.ProteinMPNN(ca_only=False, num_letters=21, node_features=128, edge_features=128, hidden_dim=128, num_encoder_layers=3,
                                   num_decoder_layers=3, augment_eps=0.0, k_neighbors=ck["num_edges"])
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.eval()
        self.omit = np.array([a in "CPX" for a in ALPHABET], dtype=np.float32)

    def sample(self, pdb_path, positions, binder_seq, seed):
        torch, U = self.torch, self.U
        torch.manual_seed(seed)
        prot = U.StructureDatasetPDB(U.parse_PDB(pdb_path), truncate=None, max_length=2000)[0]
        name = prot["name"]
        fixed = [i + 1 for i in range(len(binder_seq)) if i not in set(positions)]
        chain_id_dict = {name: (["B"], ["A"])}
        fixed_dict = {name: {"A": [], "B": fixed}}
        X, S, mask, _, chain_M, chain_enc, _, _, _, _, chain_M_pos, omit_mask, res_idx, _, _, pssm_coef, pssm_bias, pssm_lo, bias_res, _ = U.tied_featurize(
            [prot], "cpu", chain_id_dict, fixed_dict, None, None, None, None, ca_only=False)
        with torch.no_grad():
            out = self.model.sample(X, torch.randn(chain_M.shape), S, chain_M, chain_enc, res_idx, mask=mask, temperature=self.temp,
                                    omit_AAs_np=self.omit, bias_AAs_np=np.zeros(len(ALPHABET)), chain_M_pos=chain_M_pos, omit_AA_mask=omit_mask,
                                    pssm_coef=pssm_coef, pssm_bias=pssm_bias, pssm_multi=0.0, pssm_log_odds_flag=False,
                                    pssm_log_odds_mask=(pssm_lo > 0.0).float(), pssm_bias_flag=False, bias_by_res=bias_res)
        s = out["S"][0][chain_M[0] > 0].tolist()
        seq = "".join(ALPHABET[i] for i in s)
        assert len(seq) == len(binder_seq), (len(seq), len(binder_seq))
        return seq


class LigandMPNNSampler:
    """LigandMPNN subprocess wrapper preserving glycan HETATM context (--ligand_mpnn_use_atom_context 1)."""

    def __init__(
        self,
        mpnn_dir="<DATA_ROOT>/pd/tools/LigandMPNN",
        checkpoint="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt",
        temperature=0.2,
        python_bin="<DATA_ROOT>/miniforge3/envs/mpnn/bin/python",
        binder_chain="B",
    ):
        self.mpnn_dir = str(mpnn_dir)
        self.checkpoint = str(checkpoint)
        self.temp = float(temperature)
        self.python_bin = str(python_bin)
        self.binder_chain = str(binder_chain)

    def sample(self, pdb_path, positions, binder_seq, seed):
        pdb = Path(pdb_path)
        tmp_root = os.environ.get("TMPDIR", "<DATA_ROOT>/tmp")
        Path(tmp_root).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as td:
            out_dir = Path(td)
            red = " ".join(f"{self.binder_chain}{i + 1}" for i in positions)
            fixed = " ".join(f"{self.binder_chain}{i + 1}" for i in range(len(binder_seq)) if i not in set(positions))
            cmd = [
                self.python_bin,
                str(Path(self.mpnn_dir) / "run.py"),
                "--model_type", "ligand_mpnn",
                "--checkpoint_ligand_mpnn", self.checkpoint,
                "--seed", str(int(seed)),
                "--pdb_path", str(pdb),
                "--out_folder", str(out_dir),
                "--redesigned_residues", red,
                "--omit_AA", "CP",
                "--ligand_mpnn_use_atom_context", "1",
                "--number_of_batches", "1",
                "--batch_size", "4",
                "--temperature", f"{self.temp:.2f}",
            ]
            if fixed:
                cmd.extend(["--fixed_residues", fixed])
            subprocess.run(cmd, cwd=self.mpnn_dir, check=True, capture_output=True, text=True)
            fa = out_dir / "seqs" / f"{pdb.stem}.fa"
            lines = [ln.strip() for ln in fa.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
            if len(lines) < 2:
                return binder_seq
            for rec in lines[1:]:
                parts = rec.split(":")
                cand = parts[1] if len(parts) >= 2 else parts[-1]
                if len(cand) == len(binder_seq) and cp_count(cand) == 0 and sequon_count(cand) == 0:
                    return cand
            parts = lines[1].split(":")
            return parts[1] if len(parts) >= 2 else parts[-1]


def _repair_mutated_sequence(rng, cur, candidate, positions, method, forbid_sequon):
    """Ensure only `positions` changed vs `cur` and that 0 Cys / 0 Pro / 0 N-X-S/T sequons hold."""
    s = list(cur)
    pos_set = set(positions)
    for i in pos_set:
        aa = candidate[i]
        if aa in AA_ALLOWED:
            s[i] = aa
    # Repair any forbidden C/P or sequon created at or overlapping mutated positions
    for i in sorted(pos_set):
        if s[i] not in AA_ALLOWED or (forbid_sequon and seqtools.would_create_sequon("".join(s), i, s[i])):
            s[i] = sample_residue(rng, cur[i], method=method if method in ("uniform", "frequency_adjusted") else "frequency_adjusted",
                                  seq="".join(s), pos=i, forbid_sequon=forbid_sequon)
    out = "".join(s)
    if forbid_sequon and sequon_count(out) > 0:
        # Fallback: break any sequon overlapping mutated positions
        for m in re.finditer(r"(?=N[^P][ST])", out):
            st = m.start()
            for p in (st, st + 2, st + 1):
                if p in pos_set:
                    s[p] = sample_residue(rng, cur[p], method="frequency_adjusted", seq="".join(s), pos=p, forbid_sequon=True)
                    out = "".join(s)
                    break
    return out


def make_proposal(rng, cfg, chain, length, mpnn=None, seed=0):
    """One proposal for `chain` (needs chain.seq, interface_idx, plddt_res, struct). Returns dict(seq, muts, method, positions)."""
    step_n = cfg["_n_mut"]
    freeze_core = bool(cfg.get("freeze_core", False) or cfg.get("mode") == "multistate_glyco_delta")
    mut_pos_0based = parse_positions_1based(cfg.get("mutable_positions"))
    fixed_pos_0based = parse_positions_1based(cfg.get("fixed_positions"))
    mutable_mask = None
    if mut_pos_0based is not None or fixed_pos_0based is not None or freeze_core:
        mutable_mask = resolve_mutable_mask(
            length,
            interface_idx=chain.interface_idx,
            mutable_positions=mut_pos_0based,
            fixed_positions=fixed_pos_0based,
            freeze_core=freeze_core,
        )

    pos = select_positions(
        rng,
        step_n,
        length,
        chain.interface_idx,
        chain.plddt_res,
        cfg["select_positions"],
        cfg["p_nonint"],
        cfg["plddt_quantile"],
        mutable_mask=mutable_mask,
        freeze_core=freeze_core,
    )
    cur, method = chain.seq, cfg["mutation_method"]
    forbid_cp = bool(cfg.get("forbid_cp", True))
    forbid_sequon = bool(cfg.get("forbid_sequon", True))

    if not pos:
        return dict(seq=cur, muts="none", method=method, positions=[])

    if method in ("mpnn", "ligand_mpnn") and mpnn is not None and chain.struct:
        new_raw = mpnn.sample(chain.struct, pos, cur, seed)
        repaired = _repair_mutated_sequence(rng, cur, new_raw, pos, method, forbid_sequon)
        muts = {i: repaired[i] for i in pos if repaired[i] != cur[i]}
        if muts:
            seq_out = apply_mutations(cur, muts, forbid_sequon=forbid_sequon, forbid_cp=forbid_cp)
            assert_hygiene(seq_out, "mpnn proposal", forbid_cp=forbid_cp, forbid_sequon=forbid_sequon)
            return dict(seq=seq_out, muts=mutation_string(cur, seq_out), method=method, positions=pos)
        method = "frequency_adjusted"  # MPNN reproduced the current residues: fall back to safe random substitution

    rand_method = method if method in ("uniform", "frequency_adjusted") else "frequency_adjusted"
    s_buf = list(cur)
    muts = {}
    for p in pos:
        aa = sample_residue(rng, s_buf[p], method=rand_method, seq="".join(s_buf), pos=p, forbid_sequon=forbid_sequon)
        s_buf[p] = aa
        muts[p] = aa
    new = apply_mutations(cur, muts, forbid_sequon=forbid_sequon, forbid_cp=forbid_cp)
    assert_hygiene(new, "random proposal", forbid_cp=forbid_cp, forbid_sequon=forbid_sequon)
    return dict(seq=new, muts=mutation_string(cur, new), method=rand_method, positions=pos)
