"""Persistent Chai-1 predictor: models and ESM stay resident in the process, supporting both single-state bare mode
and general N-state / 2-state (Glyco - Bare) prediction with covalent restraints and configurable diffusion timesteps.
Uses chai_lab's own run_folding_on_context (v0.6.1) so numerics match run_inference; supports CPU mocking in tests."""
from __future__ import annotations

from contextlib import contextmanager
import inspect
from pathlib import Path
import time

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - CPU unit tests without torch
    torch = None

from . import metrics, scoring, seqtools
from .glyco import build_state_fasta, build_state_restraints
from .seqtools import assert_hygiene, assert_no_cp
from .structure import SUGAR_RESNAMES, load_complex, load_state_structure

_PATCHED = False
_ESM_CACHE = {}


def _no_grad_deco(fn):
    return torch.no_grad()(fn) if torch is not None else fn


def _to_numpy(arr):
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "float"):
        arr = arr.float()
    if hasattr(arr, "numpy"):
        return arr.numpy()
    return np.asarray(arr, dtype=float)


def _scalar(val):
    return float(val.item()) if hasattr(val, "item") else float(val)


def _accepts_kwarg(fn, kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.name == kw or p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def install_patches():
    """Idempotent monkeypatches of chai_lab (module-level caches only; no change to model math)."""
    global _PATCHED
    if _PATCHED:
        return
    import chai_lab.chai1 as c1
    from chai_lab.data.dataset.embeddings import esm as esm_mod

    orig_load, loaded = c1.load_exported, {}

    def cached_load(comp_key, device):
        key = (comp_key, str(device))
        if key not in loaded:
            loaded[key] = orig_load(comp_key, device)
        return loaded[key]

    c1.load_exported = cached_load

    @contextmanager
    def resident_esm(device):
        if not esm_mod._esm_model:
            path = esm_mod.downloads_path.joinpath("esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt")
            esm_mod.download_if_not_exists(esm_mod.ESM_URL, path)
            esm_mod._esm_model.append(torch.jit.load(path).to(device))
        [model] = esm_mod._esm_model
        model.eval()
        yield model  # stays on the GPU (original moves it back to CPU after every call)

    esm_mod.esm_model = resident_esm
    orig_ctx = esm_mod._get_esm_contexts_for_sequences

    def cached_ctx(prot_sequences, device):
        missing = {s for s in prot_sequences if s not in _ESM_CACHE}
        if missing:
            if len(_ESM_CACHE) > 400:
                _ESM_CACHE.clear()
            _ESM_CACHE.update(orig_ctx(missing, device))
        return {s: _ESM_CACHE[s] for s in prot_sequences}

    esm_mod._get_esm_contexts_for_sequences = cached_ctx
    _PATCHED = True


class ChaiPredictor:
    def __init__(self, target_seq, cfg, device="cuda:0", chai_mod=None):
        if chai_mod is None:
            install_patches()
            import chai_lab.chai1 as c1
            self.c1 = c1
        else:
            self.c1 = chai_mod
        self.target = target_seq
        self.cfg = cfg
        self.device = torch.device(device) if (torch is not None and isinstance(device, str)) else device

    @_no_grad_deco
    def fold(self, binder_seq, n_samples, seed, out_dir):
        """Returns chai StructureCandidates (cif files in out_dir, token-level pae/plddt tensors)."""
        assert_no_cp(binder_seq, "binder")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fasta = out_dir / "in.fasta"
        fasta.write_text(f">protein|name=A\n{self.target}\n>protein|name=B\n{binder_seq}\n", encoding="utf-8")
        ctx = self.c1.make_all_atom_feature_context(
            fasta, output_dir=out_dir, use_esm_embeddings=True, use_msa_server=False,
            use_templates_server=False, esm_device=self.device,
        )
        return self.c1.run_folding_on_context(
            ctx, output_dir=out_dir, num_trunk_recycles=self.cfg["recycles"],
            num_diffn_timesteps=self.cfg["diffusion_steps"],
            num_diffn_samples=n_samples, seed=seed, device=self.device, low_memory=False,
        )

    def score(self, binder_seq, n_samples, seed, out_dir, spec):
        """Fold + score (legacy single-state bare mode). Returns picklable dict."""
        t0 = time.time()
        cands = self.fold(binder_seq, n_samples, seed, out_dir)
        t1 = time.time()
        pae, plddt = _to_numpy(cands.pae), _to_numpy(cands.plddt)
        samples, cxs = [], []
        for i, cif in enumerate(cands.cif_paths):
            cx = load_complex(cif)
            assert cx.binder.n_res == len(binder_seq) and cx.target.n_res == len(self.target)
            rd = cands.ranking_data[i]
            t = metrics.sample_terms(cx, pae[i], plddt[i], _scalar(rd.ptm_scores.complex_ptm), _scalar(rd.ptm_scores.interface_ptm), self.cfg)
            t["aggregate_score"] = _scalar(rd.aggregate_score)
            samples.append(t)
            cxs.append(cx)
        agg = scoring.aggregate(samples, spec, self.cfg.get("aggregate", "mean"))
        ok = [i for i, s in enumerate(samples) if s["gate_pass"]] or list(range(len(samples)))
        rep = max(ok, key=lambda i: samples[i]["aggregate_score"])
        nt = len(self.target)
        return {
            "sequence": binder_seq, "seed": seed, "samples": samples, "agg": agg, "rep": rep,
            "cif_paths": [str(p) for p in cands.cif_paths], "plddt_res": plddt[:, nt:].mean(0).tolist(),
            "interface_idx": metrics.interface_positions(cxs[rep], self.cfg["interface_dist"]).tolist(),
            "t_fold": t1 - t0, "t_score": time.time() - t1,
        }

    def build_state_inputs(self, state_spec: dict, seq_vars: dict[str, str], out_dir: Path) -> tuple[Path, Path | None]:
        """Materialize Chai-1 FASTA and optional covalent restraint CSV for a state."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fasta = out_dir / "in.fasta"
        fasta_txt = build_state_fasta(state_spec["entities"], seq_vars)
        fasta.write_text(fasta_txt, encoding="utf-8")

        restraint_path: Path | None = None
        rst_csv = state_spec.get("restraints_csv")
        if rst_csv is None and state_spec.get("restraints"):
            rst_csv = build_state_restraints(state_spec["restraints"])
        if rst_csv:
            restraint_path = out_dir / "restraints.csv"
            restraint_path.write_text(rst_csv, encoding="utf-8")
        return fasta, restraint_path

    @_no_grad_deco
    def fold_state(self, state_spec: dict, seq_vars: dict[str, str], n_samples: int, seed: int, out_dir, diffn_timesteps=None):
        """Fold one state inside the resident Chai-1 session with optional covalent restraints."""
        forbid_cp = bool(self.cfg.get("forbid_cp", True))
        forbid_seq = bool(self.cfg.get("forbid_sequon", True))
        for k, s in seq_vars.items():
            assert_hygiene(s, f"seq[{k}]", forbid_cp=forbid_cp, forbid_sequon=forbid_seq)

        fasta, restraint_path = self.build_state_inputs(state_spec, seq_vars, Path(out_dir))
        ctx_kwargs = dict(
            output_dir=Path(out_dir),
            use_esm_embeddings=True,
            use_msa_server=False,
            use_templates_server=False,
            esm_device=self.device,
        )
        fold_kwargs = dict(
            output_dir=Path(out_dir),
            num_trunk_recycles=int(self.cfg["recycles"]),
            num_diffn_timesteps=int(diffn_timesteps if diffn_timesteps is not None else self.cfg["diffusion_steps"]),
            num_diffn_samples=int(n_samples),
            seed=int(seed),
            device=self.device,
            low_memory=False,
        )
        if restraint_path is not None:
            if _accepts_kwarg(self.c1.make_all_atom_feature_context, "constraint_path"):
                ctx_kwargs["constraint_path"] = restraint_path
            elif _accepts_kwarg(self.c1.run_folding_on_context, "constraint_path"):
                fold_kwargs["constraint_path"] = restraint_path
        ctx = self.c1.make_all_atom_feature_context(fasta, **ctx_kwargs)
        return self.c1.run_folding_on_context(ctx, **fold_kwargs)

    def score_state(
        self,
        state_spec: dict,
        seq_vars: dict[str, str],
        n_samples: int,
        seed: int,
        out_dir,
        diffn_timesteps=None,
        core_ref=None,
        core_positions_0based=None,
    ) -> dict:
        """Fold + score a single arbitrary state (preserving carbohydrate HETATMs when has_glycan=True)."""
        t0 = time.time()
        cands = self.fold_state(state_spec, seq_vars, n_samples, seed, out_dir, diffn_timesteps=diffn_timesteps)
        t1 = time.time()
        pae, plddt = _to_numpy(cands.pae), _to_numpy(cands.plddt)
        has_glycan = bool(state_spec.get("has_glycan", False))
        b_cid = state_spec.get("binder_chain", "B")
        t_cid = state_spec.get("target_chain", "A")
        st_loss = state_spec.get("loss") or self.cfg["loss"]
        st_weights = state_spec.get("loss_weights") if state_spec.get("loss_weights") is not None else self.cfg["loss_weights"]
        spec = scoring.parse_loss(st_loss, st_weights)

        samples, structs = [], []
        for i, cif in enumerate(cands.cif_paths):
            st = load_state_structure(cif, keep_glycans=has_glycan)
            rd = cands.ranking_data[i]
            t = metrics.state_sample_terms(
                st,
                pae[i],
                plddt[i],
                _scalar(rd.ptm_scores.complex_ptm),
                _scalar(rd.ptm_scores.interface_ptm),
                self.cfg,
                binder_chain=b_cid,
                target_chain=t_cid,
                has_glycan=has_glycan,
                core_ref=core_ref,
                core_positions_0based=core_positions_0based,
                ptm_scores=rd.ptm_scores,
            )
            t["aggregate_score"] = _scalar(rd.aggregate_score)
            samples.append(t)
            structs.append(st)

        agg = scoring.aggregate(samples, spec, self.cfg.get("aggregate", "mean"))
        ok = [i for i, s in enumerate(samples) if s.get("gate_pass", True)] or list(range(len(samples)))
        rep = max(ok, key=lambda i: samples[i]["aggregate_score"])
        rep_st = structs[rep]
        prot_chains = [
            c for c in rep_st.chain_order
            if not all(r in SUGAR_RESNAMES for r in rep_st.chains[c].resnames)
        ] or list(rep_st.chain_order)
        use_b_cid = b_cid if b_cid in rep_st.chains else prot_chains[-1]
        cursor = 0
        b_start, b_end = 0, plddt.shape[1]
        for c in prot_chains:
            n_r = rep_st.chains[c].n_res
            if c == use_b_cid:
                b_start, b_end = cursor, min(plddt.shape[1], cursor + n_r)
                break
            cursor += n_r
        iface = metrics.interface_positions_multi(rep_st, binder_chain=use_b_cid, dist=float(self.cfg["interface_dist"]))
        return {
            "state": state_spec["name"],
            "has_glycan": has_glycan,
            "samples": samples,
            "agg": agg,
            "rep": rep,
            "rep_cif": str(cands.cif_paths[rep]),
            "cif_paths": [str(p) for p in cands.cif_paths],
            "plddt_res": plddt[:, b_start:b_end].mean(0).tolist(),
            "interface_idx": iface.tolist(),
            "t_fold": t1 - t0,
            "t_score": time.time() - t1,
        }

    def score_multistate(
        self,
        states_cfg: list[dict],
        seq_or_vars,
        n_samples: int,
        seed: int,
        out_dir,
        step: int = 0,
        total_steps: int = 1,
        core_ref_map: dict | None = None,
        core_positions_0based=None,
        extra: dict | None = None,
    ) -> dict:
        """Score 1..N states in the same GPU-resident Chai-1 session and evaluate the multistate objective."""
        seq_vars = {"binder": seq_or_vars} if isinstance(seq_or_vars, str) else dict(seq_or_vars)
        binder_seq = seq_vars.get("binder") or next(iter(seq_vars.values()))
        diffn_steps = seqtools.diffusion_timesteps_for_step(
            step,
            total_steps,
            self.cfg.get("diffn_timesteps_schedule"),
            default=int(self.cfg.get("diffusion_steps", 200)),
        )
        state_results: dict[str, dict] = {}
        state_aggs: dict[str, dict] = {}
        iface_union: set[int] = set()
        t_fold_tot = 0.0
        t_score_tot = 0.0
        core_ref_map = core_ref_map or {}

        for idx, st_spec in enumerate(states_cfg):
            sname = st_spec["name"]
            st_dir = Path(out_dir) / sname
            cref = core_ref_map.get(sname) or core_ref_map.get("default")
            res = self.score_state(
                st_spec,
                seq_vars,
                n_samples=n_samples,
                seed=int(seed) + idx * 17,
                out_dir=st_dir,
                diffn_timesteps=diffn_steps,
                core_ref=cref,
                core_positions_0based=core_positions_0based,
            )
            state_results[sname] = res
            state_aggs[sname] = res["agg"]
            iface_union.update(int(p) for p in res["interface_idx"])
            t_fold_tot += res["t_fold"]
            t_score_tot += res["t_score"]

        obj = scoring.evaluate_multistate_objective(state_aggs, states_cfg, self.cfg, extra=extra)
        gate_states = [st["name"] for st in states_cfg if st.get("require_gate", False)]
        if gate_states:
            gate_frac = min(state_aggs[sn].get("gate_frac", 1.0) for sn in gate_states)
            gate_contact_frac = min(state_aggs[sn].get("gate_contact_frac", 1.0) for sn in gate_states)
            gate_interface_frac = min(state_aggs[sn].get("gate_interface_frac", 1.0) for sn in gate_states)
        else:
            primary = states_cfg[0]["name"]
            gate_frac = state_aggs[primary].get("gate_frac", 1.0)
            gate_contact_frac = state_aggs[primary].get("gate_contact_frac", 1.0)
            gate_interface_frac = state_aggs[primary].get("gate_interface_frac", 1.0)

        primary = states_cfg[0]["name"]
        primary_agg = dict(state_aggs[primary])
        primary_agg.update({
            "loss": obj["loss"],
            "J": obj["J"],
            "gate_frac": gate_frac,
            "gate_contact_frac": gate_contact_frac,
            "gate_interface_frac": gate_interface_frac,
        })
        for k, v in obj.items():
            if k not in ("loss", "J", "objective_type"):
                primary_agg[k] = v

        return {
            "sequence": binder_seq,
            "seq_vars": seq_vars,
            "seed": seed,
            "diffn_timesteps": diffn_steps,
            "states": state_results,
            "state_aggs": state_aggs,
            "objective": obj,
            "agg": primary_agg,
            "rep": state_results[primary]["rep"],
            "cif_paths": state_results[primary]["cif_paths"],
            "rep_cifs": {sn: sr["rep_cif"] for sn, sr in state_results.items()},
            "plddt_res": state_results[primary]["plddt_res"],
            "interface_idx": sorted(iface_union),
            "t_fold": t_fold_tot,
            "t_score": t_score_tot,
        }
