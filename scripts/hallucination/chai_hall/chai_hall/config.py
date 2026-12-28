"""Configuration: defaults, YAML loading, `key=value` overrides, and general multistate / glyco-delta state builders."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .glyco import build_chai1_covalent_restraints

AA3 = dict(
    ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I",
    LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V",
)

DEFAULTS = dict(
    name="run", job=None, out_root="<DATA_ROOT>/pd/runs", log_dir="<DATA_ROOT>/logs", run_dir=None,
    # mode: single (legacy bare) | multistate (general AFhall 1..N states) | multistate_glyco_delta (2-state Glyco - Bare)
    mode="single",
    states=None,
    seq_vars=None,
    seq_lengths=None,
    multistate_objective=None,
    # target (Chai-1 Sushi4 model cut to 574-636; N624 = 51st residue = index 50; optional when monomer/de-novo)
    target_pdb="<DATA_ROOT>/pd/runs/2026-11-20_N624_dryrun20_archive/target/target_Sushi4_574-636.pdb",
    target_seq=None,
    target_chain="A",
    site_index=50,
    site_resname="ASN",
    target_n_pos_1based=None,
    glycoform="A3G0F",
    # start sequences: explicit list, or tsv (column 'sequence', optional 'design_id'), or random of binder_length
    seqs=None, seq_file=None, seq_ids=None, binder_length=80, n_chains=1, seed=1,
    # MCMC & AFhall annealing schedules
    steps=200, proposals_per_step=4, n_samples=3, aggregate="mean", T_init=0.02, half_life=150.0, temp_schedule="exp", T_final=None, margin=0.02,
    refresh_every=5, mutation_rate="3-1", mutation_method="mpnn", mpnn_temp=0.3, select_positions="interface", interface_dist=6.0,
    p_nonint=0.1, plddt_quantile=0.5,
    freeze_core=False,
    mutable_positions=None,
    fixed_positions=None,
    forbid_cp=True,
    forbid_sequon=True,
    # Chai-1
    recycles=3, diffusion_steps=200, diffn_timesteps_schedule=None, workers=2, threads_per_worker=8,
    # score
    loss="plddt,iptm,ipsae,i_pae,ptm", loss_weights="1,1,2,1,0.5", ipsae_pae_cutoff=10.0, i_con_cutoff=14.0, i_con_k=10,
    glyco_objective_weights=dict(
        w1_ipsae_glyco=2.0,
        w2_delta_iptm=1.5,
        w3_delta_ipsae=1.5,
        w4_rmsd_core=0.5,
        w5_clash_glyco=1.0,
        w6_tmol_de=0.0,
    ),
    core_ref_pdb=None,
    glycan_clash_dist=2.2,
    # hard gates (evaluated on every proposal)
    n624_contact_dist=4.5, interface_cb_dist=8.0, n624_min_binder_res=2, gate_min_frac=0.6, gate_penalty=1.0,
    # final re-scoring of the best sequences with fresh seeds
    final_top_k=5, final_samples=5, final_seed_base=9000000,
    # optional tmol interaction energy post-step: off | accepted | final | periodic
    tmol_mode="off", tmol_max_energy=None, tmol_every=0,
    write_jsonl=True,
    # test hook: {step: [full binder sequences]} injected as extra proposals (used for the smoke test)
    force_proposals=None,
    mpnn_dir="<DATA_ROOT>/pd/tools/ProteinMPNN", mpnn_weights="v_48_020",
    ligand_mpnn_dir="<DATA_ROOT>/pd/tools/LigandMPNN",
    ligand_mpnn_weights="<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt",
)


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as fh:
            user = yaml.safe_load(fh) or {}
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        for k, v in user.items():
            if k == "glyco_objective_weights" and isinstance(v, dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    for item in overrides:
        k, v = item.split("=", 1)
        if k not in DEFAULTS:
            raise KeyError(f"unknown config key {k}")
        parsed = yaml.safe_load(v)
        if k == "glyco_objective_weights" and isinstance(parsed, dict):
            cfg[k].update(parsed)
        else:
            cfg[k] = parsed
    for k in ("loss_weights", "mutation_rate", "seq_ids"):
        if cfg[k] is not None:
            cfg[k] = str(cfg[k]) if k != "seq_ids" else cfg[k]
    if cfg["mode"] == "multistate_glyco_delta":
        cfg["freeze_core"] = True
    return cfg


def parse_positions_1based(spec):
    """Parse 1-based position spec (list of ints or '12,14-18') into sorted unique 0-based indices."""
    if spec is None or spec == "":
        return None
    out = set()
    if isinstance(spec, str):
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                lo, hi = tok.split("-", 1)
                for p in range(int(lo), int(hi) + 1):
                    if p < 1:
                        raise ValueError(f"1-based position must be >= 1, got {p}")
                    out.add(p - 1)
            else:
                p = int(tok)
                if p < 1:
                    raise ValueError(f"1-based position must be >= 1, got {p}")
                out.add(p - 1)
    else:
        for p in spec:
            ip = int(p)
            if ip < 1:
                raise ValueError(f"1-based position must be >= 1, got {ip}")
            out.add(ip - 1)
    return sorted(out)


def target_sequence(pdb_path, chain="A"):
    """One-letter sequence of the target chain from ATOM records (CA atoms). Supports PDB or mmCIF."""
    p = Path(pdb_path)
    if p.suffix.lower() == ".cif":
        from .structure import load_state_structure

        st = load_state_structure(p, chain_ids=[chain], keep_glycans=False)
        cd = st.chains[chain]
        return "".join(AA3[r] for r in cd.resnames)
    seq = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == chain:
                seq.append(AA3[line[17:20]])
    return "".join(seq)


def build_glyco_delta_states(cfg, target_seq: str) -> list[dict]:
    """Build the 2-state (glyco + bare) state specs for Stage-2C directed evolution."""
    if cfg.get("target_n_pos_1based") is not None:
        n_pos_1based = int(cfg["target_n_pos_1based"])
    else:
        n_pos_1based = int(cfg["site_index"]) + 1
    gf = str(cfg.get("glycoform") or "A3G0F")
    restraint_csv = build_chai1_covalent_restraints(n_pos_1based, glycan_chain="C", protein_chain="A")
    return [
        {
            "name": "glyco",
            "weight": 1.0,
            "has_glycan": True,
            "binder_chain": "B",
            "target_chain": "A",
            "entities": [
                {"type": "protein", "name": "target", "sequence": target_seq},
                {"type": "protein", "name": "binder", "seq_ref": "binder"},
                {"type": "glycan", "name": f"N{n_pos_1based}_{gf}", "glycoform": gf},
            ],
            "restraints_csv": restraint_csv,
            "loss": cfg.get("loss", "plddt,iptm,ipsae_min"),
            "loss_weights": cfg.get("loss_weights", "1,1,2"),
            "require_gate": True,
        },
        {
            "name": "bare",
            "weight": -1.0,
            "has_glycan": False,
            "binder_chain": "B",
            "target_chain": "A",
            "entities": [
                {"type": "protein", "name": "target", "sequence": target_seq},
                {"type": "protein", "name": "binder", "seq_ref": "binder"},
            ],
            "restraints_csv": None,
            "loss": cfg.get("loss", "plddt,iptm,ipsae_min"),
            "loss_weights": cfg.get("loss_weights", "1,1,2"),
            "require_gate": False,
        },
    ]


def resolve_states(cfg, target_seq: str | None = None) -> list[dict]:
    """Resolve list of state specifications for single, multistate (AFhall), or multistate_glyco_delta."""
    if cfg.get("states"):
        out = []
        for idx, raw in enumerate(cfg["states"]):
            st = copy.deepcopy(raw)
            st.setdefault("name", f"state{idx}")
            st.setdefault("weight", 1.0)
            st.setdefault("has_glycan", any(str(e.get("type", "")).lower() == "glycan" for e in st.get("entities", [])))
            st.setdefault("binder_chain", "B" if len(st.get("entities", [])) >= 2 else "A")
            st.setdefault("target_chain", "A" if len(st.get("entities", [])) >= 2 else None)
            st.setdefault("require_gate", False)
            out.append(st)
        return out
    if cfg.get("mode") == "multistate_glyco_delta":
        if not target_seq:
            raise ValueError("target_seq is required for multistate_glyco_delta mode")
        return build_glyco_delta_states(cfg, target_seq)
    if target_seq:
        return [
            {
                "name": "complex",
                "weight": 1.0,
                "has_glycan": False,
                "binder_chain": "B",
                "target_chain": "A",
                "entities": [
                    {"type": "protein", "name": "target", "sequence": target_seq},
                    {"type": "protein", "name": "binder", "seq_ref": "binder"},
                ],
                "require_gate": True,
            }
        ]
    return [
        {
            "name": "monomer",
            "weight": 1.0,
            "has_glycan": False,
            "binder_chain": "A",
            "target_chain": None,
            "entities": [{"type": "protein", "name": "binder", "seq_ref": "binder"}],
            "require_gate": False,
        }
    ]
