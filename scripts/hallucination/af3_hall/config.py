"""Configuration defaults, YAML/JSON loading, general N-state builders, and target resolution."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
}

DEFAULTS: dict[str, Any] = {
    "name": "af3_hall_run",
    "job": None,
    "out_dir": None,
    "out_root": "<DATA_ROOT>/pd/runs",
    "log_dir": "<DATA_ROOT>/logs",
    "tmp_root": "<DATA_ROOT>/tmp",
    "jax_cache_dir": "<DATA_ROOT>/tmp/jax_cache_af3",
    "af3_dir": "/opt/soft/alphafold3",
    "model_dir": "/opt/soft/alphafold3/models",
    "db_dir": "/opt/soft/alphafold3/public_databases",
    # General multistate spec (1..N states). When None, built from `oligo` or `glycoform`+`target_*`.
    "states": None,
    "oligo": None,
    "include_bare": True,
    # Target / fixed receptor config (used when building binder+target / glyco_delta presets)
    "target_seq": None,
    "target_fasta": None,
    "target_pdb": None,
    "target_chain": "A",
    "target_n624_1based": 51,
    "target_n_pos": None,
    "glycoform": None,
    "target_msa_json": None,
    "target_crop_range": None,
    # Optional in-loop intact-CTLD clash repulsion (when optimizing 63-aa Sushi4)
    "ctld_clash_ref_cif": None,
    "ctld_clash_weight": 0.0,
    "ctld_s4_ref_range": [139, 201],
    "ctld_pred_s4_range": None,
    "ctld_exclude_ranges": [],
    "ctld_hv_cutoff": 2.5,
    "ctld_ca_cutoff": 3.8,
    # Optional scoped alignment / Sushi4 contact range / AF3-native arm2 CTLD repulsion
    "align_res_range": None,
    "sushi4_res_range": None,
    "ctld_res_range": None,
    "w_arm2_ctld": 0.0,
    "w_arm2_ctld_trigger": 0.0,
    "save_accepted_cifs": False,
    # `solubility` loss (af3_hall/solubility.py): drivers push exposed hydrophobicity down / exposed charge up / pI away from 7.4 PAST the natural median, guards stop degenerate sequences
    "solubility_log": False,  # also compute/log sol_* metrics when the loss is not used
    "solubility_sasa_context": "monomer",  # monomer = chain alone (expressed monomer; interface counts as surface) | complex
    "solubility_chain_agg": "mean",  # mean | max over mutable chains
    "solubility_reference": None,  # path to a reference JSON (default: solubility_reference.json next to the module)
    "solubility_target_pct": 10,  # stretch target: natural p10 (exposed hydrophobic) / p90 (exposed charge); 5 = more ambitious, 25 = milder
    "solubility_w_hyd": 1.0,  # drivers
    "solubility_w_chg": 1.0,
    "solubility_w_pi": 1.0,
    "solubility_w_comp": 1.0,  # guards
    "solubility_w_lc": 1.0,
    "solubility_w_zd": 1.0,
    "save_trajectory": "accepted",  # accepted | all; per-step CIFs of ALL states in <run>/trajectory/ are ALWAYS written (accepted steps); all = + rejected candidates
    # Lineage / MC2 export metadata
    "arm": "glyco",
    "hotspot_mode": "STEM_FUC",
    "source_backbone": None,
    "export_mc2_tsv": None,
    # Evolving sequence start & reference pose
    "binder_seq": None,
    "seqs": None,
    "seq_file": None,
    "seq_ids": None,
    "binder_length": 80,
    "ref_cif": None,
    # AF3 inference parameters (Stage 2C fast defaults: REC=3, S=1)
    "backend": "in_memory",
    "num_recycles": 3,
    "num_diffusion_samples": 1,
    "flash_attention": "triton",
    "buckets": [256, 384, 512, 768, 1024, 1536, 2048],
    # Optional tmol FastRelax of every predicted state BEFORE scoring (CLI --fastrelax); see af3_hall/relax.py
    "fastrelax": False,
    "relax_scope": "all",  # all = whole-complex Cartesian FastRelax | shell = backbone-fixed interface side-chain repack+min
    "relax_repeats": 1,
    "relax_shell": 8.0,  # shell scope: relax residues of the mutable chain(s) within this distance (A) of the other chains
    "relax_cartesian": True,
    "relax_on_fail": "raise",  # raise | skip (keep the raw AF3 structure and flag relax ok=False)
    "relax_python": "<DATA_ROOT>/miniforge3/envs/rfd4/bin/python",
    "relax_device": "cuda:0",
    "relax_timeout_s": 900,
    # AFhall annealing MCMC parameters
    "seed": 0,
    "fixed_eval_seed": None,  # Optional fixed AF3 diffusion seed across MCMC steps to eliminate single-seed pose lottery
    "steps": None,
    # W11-27 / Workstream 1B: Marginal-gain plateau stopping & optional dead-seed early kill
    "plateau_enabled": True,
    "min_steps": 60,
    "plateau_patience": 45,
    "plateau_min_delta": 0.05,
    "max_zero_improve_steps": 8,
    "min_improvements_for_plateau": 5,
    "plateau_improve_window": 5,
    "plateau_marginal_gain": 0.035,
    "plateau_min_distinct_seeds": 2,
    "plateau_tail_patience": 6,
    "max_no_improve_steps": 18,
    "max_steps": 300,
    "t_min": 0.05,
    "early_kill_step": None,
    "early_kill_metric": "glycan_iptm",
    "early_kill_min_value": 0.20,
    # W11-51: Hard Step-0 AF3 preflight gate (0 / None legacy off; Track 4 sets min_c45=5, max_full_bare=0)
    "preflight_step0_min_c45": 0,
    "preflight_step0_max_full_bare": None,
    "proposals_per_step": 1,
    "T_init": 0.05,
    "half_life": 50.0,
    "temp_schedule": "exp",
    "T_final": None,
    "margin": 0.0,
    "mutation_rate": "3-1",
    "mutation_method": "blosum",
    "blosum_temp": 1.0,
    "wf_cap_frac": 0.12,
    "w_max_count": None,
    "mpnn_dir": "<DATA_ROOT>/pd/tools/LigandMPNN",
    "mpnn_weights": "proteinmpnn_v_48_020",
    "mpnn_python": "<DATA_ROOT>/miniforge3/envs/mpnn/bin/python",
    "mpnn_checkpoint": "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/ligandmpnn_v_32_010_25.pt",
    "mpnn_refresh_interval": 5,
    "mpnn_temp": 0.3,
    # General mutable-position mask & sequence hygiene
    "mask_mode": "auto",  # auto | interface | all | explicit | surface (only solvent-exposed residues mutate)
    "mask_states": None,
    "interface_dist": 6.0,
    "explicit_positions": None,
    "surface_cutoff": 0.25,  # mask_mode=surface: relative SASA >= this counts as surface
    "mask_exclude": None,  # 1-based functional residues that must never mutate: [12, 30-33] (all protomers) or {A: [12], B: [5-7]}
    "p_nonint": 0.0,
    "mask_refresh_interval": 0,
    "lazy_bare_interval": 1,
    # Phase 2 Fix 1: Lazy 2-seed min(s1, s2) gating + rotating seed pool
    "lazy_two_seed": False,
    "two_seed_gate_iptm": 0.25,
    "seed_pool": None,
    "seed_rotate_interval": 15,
    "second_seed_offset": 100,
    "eval_second_seed": None,
    # Phase 2 Fix 2: In-loop lazy apo monomer state (bucket 256, every 3 steps + eager on improve)
    "include_apo": False,
    "lazy_apo_interval": 3,
    "apo_bucket": 256,
    "apo_plddt_target": 0.85,
    "apo_ptm_target": 0.70,
    "apo_holo_rmsd_max": 1.5,
    "w_apo_plddt": 0.0,
    "w_apo_ptm": 0.0,
    "w_apo_holo_rmsd": 0.0,
    "apo_holo_pocket_cutoff_A": 5.0,
    "apo_holo_pocket_sc_rmsd_max": 1.0,
    "w_apo_holo_pocket_sc_rmsd": 0.0,
    "w_apo_solubility": 0.0,
    # Wave 12 Track 4: Deep-Polar-DE (Rosetta -include_sugars polar glycan interface energy + directional BUNS_gly_OH + pocket protein BUNS)
    "deep_polar_de_enabled": False,
    "w_polar_gly_energy": 0.80,
    "polar_gly_energy_scale": 12.0,
    "w_buns_gly_oh": 0.25,
    "w_buns_prot_pocket": 0.0,
    "buns_prot_pocket_cutoff_A": 5.0,
    "w_fa_rep_if_gly": 0.15,
    "fa_rep_if_gly_free": 40.0,
    "fa_rep_if_gly_scale": 50.0,
    "fa_rep_if_gly_cap": 0.60,
    "w_bsa_prot_anchor": 0.40,
    "bsa_prot_anchor_min": 450.0,
    "bsa_prot_anchor_max": 850.0,
    "bsa_prot_anchor_min_c45": 8,
    "polar_energy_rosetta_bin": "/opt/soft/rosetta/rosetta_bin_linux_2021.16.61629_bundle/main/source/bin/score_jd2.mpi.linuxgccrelease",
    "polar_energy_fail_loud": True,
    "decoy_n523_seq": None,
    "decoy_n523_n_pos": 51,
    "decoy_n523_glycoform": None,
    "w_decoy_n523": 0.0,
    "decoy_n523_floor": 0.20,
    "exclude_aa": "CP",
    "forbid_sequon": True,
    "allow_init_forbidden": False,
    # Composable losses (registered via @register_loss)
    "losses": None,
    "loss_weights": None,
    # Glyco-delta plugin weights: J = w1*ipSAE_min_glyco + w2*(ipTM_glyco-ipTM_bare) + w3*d_ipSAE_min + w4*hbonds - w5*RMSD_core
    "w1_ipsae_glyco": 1.0,
    "w2_delta_iptm": 1.0,
    "w3_delta_ipsae": 1.0,
    "w4_hbonds_glycan": 0.05,
    "hbonds_glycan_cap": 12,
    "w5_rmsd_core": 0.10,
    "w_glycan_contacts": 0.0,
    "w_nonstem_sugars": 0.0,
    "w_ch_pi": 0.0,
    "ch_pi_cap": 4,
    "ch_pi_min_dist": 0.0,
    "ch_pi_max_dist": 5.0,
    "ch_pi_trp_tyr_only": False,
    "ch_pi_target_chains": None,
    "w_binder_plddt": 0.0,
    "w_stereo_penalty": 0.0,
    # Phase 2 Fix 3 & Phase 3 Fix 5: Glycan pocket burial (sub_epitope vs top2_nonroot) + buried unsatisfied -OH
    "burial_mode": "sub_epitope",
    "w_f_bur_gly": 0.0,
    "f_bur_gly_target": 0.60,
    "w_buried_unsat_oh": 0.0,
    # Phase 2 Fix 4: Rigidity / secondary-structure guard
    "ss_frac_min": 0.55,
    "n_ss_segments_min": 3,
    "max_single_helix_frac_max": 0.55,
    "rg_norm_max": 2.55,
    "w_ss_frac": 0.0,
    "w_ss_segments": 0.0,
    "w_single_helix": 0.0,
    "w_rg_norm": 0.0,
    # Phase 2 Fix 5: Raw AF3 stereo tolerance + two-tier hard-reject vs soft binder-sugar clash
    "glyco_stereo_raw_af3": True,
    "hard_reject_stereo_hack": False,
    "glyco_hard_fail_loss": 1e6,
    "glyco_clash_cutoff": 2.20,
    "glyco_severe_clash_cutoff": 1.85,
    "glyco_min_clash_hard_cutoff": 1.50,
    "glyco_hard_clash_185_min_count": 2,
    "glyco_hard_clash_220_min_count": 6,
    "w_sugar_clash": None,  # Defaults to 0.40 when hard_reject_stereo_hack=True, 0.0 in legacy mode
    "glyco_contact_anomer_cutoff": 4.5,
    "glyco_max_inter_sugar_bond": 2.20,
    "glyco_min_rg_ratio": 0.60,
    "w_rg_penalty": 0.0,
    "w_excess_sushi4": 0.0,
    "sushi4_max_contacts": 14,
    # Phase 2 Fix 6: Sub-epitope mean glycan_iptm + bounded full_bare steric exclusion map + periodic MPNN projection
    "glycan_iptm_agg": "max",
    "glycan_sub_epitope_chains": None,
    "w_glycan_iptm": 0.0,
    "w_ipsae_glycan": 0.0,
    "w_protein_iptm_pen": 0.0,
    "protein_iptm_floor": 0.15,
    "w_forbidden_aa": 0.0,
    # W11-59 / W11-60 Multi-Gal Per-Sugar Enforcement (Gal-L/M/N: >=1 Trp/Tyr CH-pi <= 4.8 A, >=2 axial Gal-O4 H-bonds <= 3.2 A, 0 buried OH; core-Fuc/stem penalty)
    "w11_59_enabled": False,
    "w11_59_gal_chains": None,
    "w11_59_stem_chains": ["C", "D", "E", "F", "G", "H"],
    "w11_59_ch_pi_max_dist": 4.8,
    "w11_59_o4_hbond_max_dist": 3.2,
    "w_w11_59_per_gal_pass": 1.25,
    "w_w11_59_chpi_gal": 0.45,
    "w_w11_59_o4_hbonds": 0.35,
    "w_w11_59_twin_lm_bonus": 0.75,
    "w_w11_59_gal_buried_oh": 0.40,
    "w_w11_59_core_fuc_pen": 0.75,
    "w_w11_59_stem_pen": 0.25,
    "w11_59_target_gal_pair_dist_A": None,
    "w11_59_pair_dist_tol_A": 3.5,
    "w_w11_59_pair_dist_pen": 0.0,
    "full_bare_steric_cif": None,
    "full_bare_s4_range": [549, 632],
    "full_bare_exclude_ranges": [[549, 632], [630, 669]],
    "full_bare_pred_s4_range": None,
    "full_bare_clash_cutoff": 3.0,
    "w_full_bare_clash": 0.0,
    "w_full_bare_clash_trigger": 0.40,
    "w_full_bare_clash_cap": 1.60,
    "full_bare_clash_scale": 80.0,
    "mpnn_project_interval": 0,
    "mpnn_project_model": "soluble_mpnn",
    "mpnn_project_temp": 0.1,
    "mpnn_project_interface_dist": 6.0,
    "mpnn_max_mutations": 4,
    "mpnn_surface_min_rasa": 0.35,
    "mpnn_distal_cutoff": 8.0,
    "soluble_mpnn_checkpoint": "<DATA_ROOT>/pd/weights/mpnn/ligandmpnn_model_params/solublempnn_v_48_020.pt",
    "pae_cutoff": 10.0,
    "dist_cutoff": 10.0,
    "d0_glycan": 4.0,
    "hbond_cutoff": 3.5,
    # Test hook: {step: [full_seq, ...]}
    "force_proposals": None,
}

EXAMPLE_CONFIGS: dict[str, dict[str, Any]] = {
    "multistate_general": {
        "name": "af3_multistate_dimer_contrast",
        "binder_length": 70,
        "steps": 150,
        "mutation_rate": "5-1",
        "mutation_method": "blosum",
        "mask_mode": "all",
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "losses": "plddt,iptm,ptm",
        "loss_weights": "1.0,1.5,0.5",
        "states": [
            {
                "name": "homodimer",
                "weight": 1.0,
                "chains": [
                    {"type": "protein", "id": "A", "mutable": True},
                    {"type": "protein", "id": "B", "mutable": True},
                ],
            },
            {
                "name": "monomer",
                "weight": -0.5,
                "chains": [
                    {"type": "protein", "id": "A", "mutable": True},
                ],
            },
        ],
    },
    "glyco_delta": {
        "name": "stage2c_glyco_delta",
        "target_fasta": "<DATA_ROOT>/pd/inputs/sushi4.fasta",
        "target_n624_1based": 51,
        "glycoform": "A1G0F",
        "target_msa_json": "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json",
        "binder_seq": None,
        "binder_length": 80,
        "steps": 100,
        "mutation_rate": "3-1",
        "mutation_method": "blosum",
        "mask_mode": "interface",
        "interface_dist": 6.0,
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "losses": "glyco_delta",
        "w1_ipsae_glyco": 1.0,
        "w2_delta_iptm": 1.0,
        "w3_delta_ipsae": 1.0,
        "w4_hbonds_glycan": 0.05,
        "w5_rmsd_core": 0.10,
    },
    "glyco_constrained": {
        "name": "phase2_glyco_constrained",
        # Caller must provide target_fasta or target_seq matching full_bare_s4_range:
        # e.g. <DATA_ROOT>/pd/inputs/factorC/chai1/Sushi4_bare.fasta (83 aa, mature 539..621, target_n624_1based=61, full_bare_s4_range=[539, 621])
        # or 84-aa Sushi4 549..632 (target_n624_1based=51, full_bare_s4_range=[549, 632]).
        "target_fasta": None,
        "target_seq": None,
        "target_n624_1based": 51,
        "glycoform": "A3G3F",
        "target_msa_json": "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3_msa_cache/msa_full/msa_full_data.json",
        "binder_seq": None,
        "binder_length": 80,
        "steps": 100,
        "T_init": 0.25,
        "T_final": 0.05,
        "temp_schedule": "exp",
        "half_life": 35.0,
        "margin": 0.0,
        "mutation_rate": "3-1",
        "mutation_method": "ligand_mpnn_biased",
        "mask_mode": "interface",
        "interface_dist": 6.0,
        "exclude_aa": "CP",
        "forbid_sequon": True,
        "losses": "glyco_delta",
        "lazy_bare_interval": 3,
        "lazy_two_seed": True,
        "two_seed_gate_iptm": 0.25,
        "seed_pool": [11, 22, 33],
        "seed_rotate_interval": 15,
        "second_seed_offset": 100,
        "include_apo": True,
        "lazy_apo_interval": 3,
        "apo_bucket": 256,
        "apo_plddt_target": 0.85,
        "apo_ptm_target": 0.70,
        "apo_holo_rmsd_max": 1.5,
        "w_apo_plddt": 1.5,
        "w_apo_ptm": 1.0,
        "w_apo_holo_rmsd": 0.40,
        "w_apo_solubility": 0.45,
        "glycan_iptm_agg": "sub_epitope_mean",
        "d0_glycan": 4.0,
        "w5_rmsd_core": 0.0,
        "w_glycan_iptm": 1.5,
        "w_ipsae_glycan": 2.5,
        "w_protein_iptm_pen": 1.5,
        "protein_iptm_floor": 0.15,
        "w4_hbonds_glycan": 0.05,
        "hbonds_glycan_cap": 12,
        "w_ch_pi": 0.25,
        "ch_pi_cap": 3,
        "wf_cap_frac": 0.12,
    "w_max_count": None,
        "ch_pi_min_dist": 3.5,
        "ch_pi_max_dist": 4.5,
        "ch_pi_trp_tyr_only": True,
        "burial_mode": "top2_nonroot",
        "w_f_bur_gly": 0.80,
        "f_bur_gly_target": 0.55,
        "w_buried_unsat_oh": 0.15,
        "ss_frac_min": 0.55,
        "n_ss_segments_min": 3,
        "max_single_helix_frac_max": 0.55,
        "rg_norm_max": 2.55,
        "w_ss_frac": 1.5,
        "w_ss_segments": 0.5,
        "w_single_helix": 2.0,
        "w_rg_norm": 1.0,
        "glyco_stereo_raw_af3": True,
        "hard_reject_stereo_hack": True,
        "glyco_hard_fail_loss": 1e6,
        "glyco_clash_cutoff": 2.20,
        "glyco_severe_clash_cutoff": 1.85,
        "glyco_min_clash_hard_cutoff": 1.50,
        "glyco_hard_clash_185_min_count": 2,
        "glyco_hard_clash_220_min_count": 6,
        "w_sugar_clash": 0.40,
        "glyco_contact_anomer_cutoff": 4.5,
        "full_bare_steric_cif": "<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif",
        "full_bare_s4_range": [549, 632],
        "full_bare_exclude_ranges": [[549, 632], [630, 669]],
        "full_bare_clash_cutoff": 3.0,
        "w_full_bare_clash": 0.0,
        "w_full_bare_clash_trigger": 0.40,
        "w_full_bare_clash_cap": 1.60,
        "full_bare_clash_scale": 80.0,
        "mpnn_project_interval": 0,
        "mpnn_project_model": "soluble_mpnn",
        "mpnn_project_temp": 0.1,
        "mpnn_max_mutations": 4,
        "mpnn_surface_min_rasa": 0.35,
        "mpnn_distal_cutoff": 8.0,
    },
}


def _strip_yaml_comment(line: str) -> str:
    in_sq = in_dq = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq and (i == 0 or line[i - 1].isspace()):
            return line[:i]
    return line


def _parse_yaml_scalar(val: str) -> Any:
    s = val.strip()
    if s in ("", "null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s.replace("'", '"'))
        except json.JSONDecodeError:
            if s.startswith("[") and s.endswith("]"):
                inner = s[1:-1].strip()
                return [_parse_yaml_scalar(x) for x in inner.split(",")] if inner else []
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _fallback_yaml_load(text: str) -> Any:
    """Pure-Python subset YAML loader (mappings, nested lists, inline collections, scalars)."""
    stripped = text.strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        cleaned = _strip_yaml_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    if not lines:
        return {}
    if len(lines) == 1 and ":" not in lines[0][1] and not lines[0][1].startswith("- "):
        return _parse_yaml_scalar(lines[0][1])

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(lines):
            return {}, idx
        if lines[idx][1].startswith("- "):
            arr: list[Any] = []
            list_indent = lines[idx][0]
            while idx < len(lines) and lines[idx][0] == list_indent and lines[idx][1].startswith("- "):
                body = lines[idx][1][2:].strip()
                idx += 1
                if not body:
                    child, idx = _parse_block(idx, list_indent + 1)
                    arr.append(child)
                elif ":" in body and not body.startswith(("{", "[", "'", '"')):
                    k, v = body.split(":", 1)
                    item: dict[str, Any] = {}
                    v_s = v.strip()
                    if v_s:
                        item[k.strip()] = _parse_yaml_scalar(v_s)
                    else:
                        child, idx = _parse_block(idx, list_indent + 1)
                        item[k.strip()] = child
                    while idx < len(lines) and lines[idx][0] > list_indent:
                        sub_k, sub_v = lines[idx][1].split(":", 1)
                        sub_ind = lines[idx][0]
                        idx += 1
                        if sub_v.strip():
                            item[sub_k.strip()] = _parse_yaml_scalar(sub_v)
                        else:
                            child, idx = _parse_block(idx, sub_ind + 1)
                            item[sub_k.strip()] = child
                    arr.append(item)
                else:
                    arr.append(_parse_yaml_scalar(body))
            return arr, idx

        mapping: dict[str, Any] = {}
        map_indent = lines[idx][0]
        while idx < len(lines) and lines[idx][0] >= min_indent:
            ind, content = lines[idx]
            if ind < map_indent or content.startswith("- "):
                break
            if ":" not in content:
                idx += 1
                continue
            k, v = content.split(":", 1)
            key = k.strip().strip("\"'")
            val_s = v.strip()
            idx += 1
            if val_s:
                mapping[key] = _parse_yaml_scalar(val_s)
            elif idx < len(lines) and lines[idx][0] > ind:
                child, idx = _parse_block(idx, ind + 1)
                mapping[key] = child
            else:
                mapping[key] = None
        return mapping, idx

    parsed, _ = _parse_block(0, 0)
    return parsed


def _parse_scalar_or_yaml(text: str) -> Any:
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        return _fallback_yaml_load(text)


def load_config(path: str | Path | None = None, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Load default config merged with optional YAML/JSON file and `key=value` overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path is not None:
        raw_text = Path(path).read_text(encoding="utf-8")
        user = _parse_scalar_or_yaml(raw_text) or {}
        if not isinstance(user, Mapping):
            raise ValueError(f"Config file {path} must parse to a mapping")
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"Unknown config keys: {sorted(unknown)}")
        cfg.update(user)

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        if k not in DEFAULTS:
            raise KeyError(f"Unknown config key {k!r}")
        cfg[k] = _parse_scalar_or_yaml(v)

    if cfg.get("target_n_pos") is not None:
        cfg["target_n624_1based"] = int(cfg["target_n_pos"])
    else:
        cfg["target_n_pos"] = int(cfg.get("target_n624_1based", 51))
    if cfg.get("mutation_rate") is not None:
        cfg["mutation_rate"] = str(cfg["mutation_rate"])
    if cfg.get("loss_weights") is not None and not isinstance(cfg["loss_weights"], (list, tuple)):
        cfg["loss_weights"] = str(cfg["loss_weights"])
    return cfg


def _seq_from_fasta(fasta_path: Path) -> str:
    lines = fasta_path.read_text(encoding="utf-8").splitlines()
    return "".join(ln.strip() for ln in lines if ln.strip() and not ln.startswith(">")).upper()


def _seq_from_pdb(pdb_path: Path, chain: str = "A") -> str:
    seq: list[str] = []
    seen_res: set[str] = set()
    for line in pdb_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA" or line[21].strip() != chain:
            continue
        res_key = line[22:27].strip()
        if res_key in seen_res:
            continue
        seen_res.add(res_key)
        resname = line[17:20].strip()
        if resname in AA3_TO_1:
            seq.append(AA3_TO_1[resname])
    return "".join(seq)


def resolve_target_seq(cfg: Mapping[str, Any]) -> str | None:
    """Resolve uppercase 1-letter fixed receptor sequence if configured (`target_seq`/`target_fasta`/`target_pdb`)."""
    if cfg.get("target_seq"):
        return str(cfg["target_seq"]).strip().upper()
    if cfg.get("target_fasta"):
        seq = _seq_from_fasta(Path(cfg["target_fasta"]))
        if seq:
            return seq
    if cfg.get("target_pdb"):
        p = Path(cfg["target_pdb"])
        if p.suffix.lower() in (".cif", ".mmcif"):
            from .structure import load_structure

            cx = load_structure(p, target_chain=str(cfg.get("target_chain", "A")))
            seq = "".join(AA3_TO_1.get(rn, "X") for rn in cx.target.resnames)
            return seq or None
        seq = _seq_from_pdb(p, chain=str(cfg.get("target_chain", "A")))
        if seq:
            return seq
    return None


def _parse_oligo_states(oligo_str: str) -> list[dict[str, Any]]:
    """Convert AFhall `--oligo` string (e.g. 'A+', 'AB+,AA-') into general StateSpec dicts."""
    states: list[dict[str, Any]] = []
    for raw in oligo_str.split(","):
        tok = raw.strip()
        if not tok:
            continue
        sign = 1.0
        if tok.endswith("+"):
            chain_letters = tok[:-1]
            sign = 1.0
        elif tok.endswith("-"):
            chain_letters = tok[:-1]
            sign = -1.0
        else:
            chain_letters = tok
        if not chain_letters:
            raise ValueError(f"Invalid oligo token {raw!r}")
        chains = [
            {"type": "protein", "id": chr(ord("A") + i), "mutable": True, "protomer": ch}
            for i, ch in enumerate(chain_letters)
        ]
        states.append({"name": tok, "weight": sign, "chains": chains})
    return states


def build_glyco_delta_states(
    target_seq: str,
    anchor_res_1based: int,
    glycoform: str | None,
    *,
    target_msa_json: str | Path | None = None,
    include_bare: bool = True,
    include_apo: bool = False,
    apo_bucket: int = 256,
    decoy_n523_seq: str | None = None,
    decoy_n523_anchor_res_1based: int = 51,
    decoy_n523_glycoform: str | None = None,
) -> list[dict[str, Any]]:
    """Build 2-state (glyco, bare) or extended (+decoy_n523, +apo) StateSpec list from target sequence and glycoform."""
    target_entity: dict[str, Any] = {
        "type": "protein",
        "id": "A",
        "mutable": False,
        "sequence": target_seq,
    }
    if target_msa_json is not None:
        target_entity["msa_json"] = str(target_msa_json)

    binder_entity: dict[str, Any] = {
        "type": "protein",
        "id": "B",
        "mutable": True,
    }

    states: list[dict[str, Any]] = []
    if glycoform is not None:
        states.append(
            {
                "name": "glyco",
                "weight": 1.0,
                "chains": [
                    copy.deepcopy(target_entity),
                    copy.deepcopy(binder_entity),
                    {
                        "type": "glycan",
                        "anchor_chain": "A",
                        "anchor_res_1based": int(anchor_res_1based),
                        "glycoform": str(glycoform),
                    },
                ],
            }
        )
    if include_bare or glycoform is None:
        states.append(
            {
                "name": "bare",
                "weight": -1.0 if glycoform is not None else 1.0,
                "lazy": True,
                "chains": [
                    copy.deepcopy(target_entity),
                    copy.deepcopy(binder_entity),
                ],
            }
        )
    if decoy_n523_seq:
        decoy_entity: dict[str, Any] = {
            "type": "protein",
            "id": "A",
            "mutable": False,
            "sequence": str(decoy_n523_seq).strip().upper(),
        }
        if target_msa_json is not None:
            decoy_entity["msa_json"] = str(target_msa_json)
        decoy_chains: list[dict[str, Any]] = [
            decoy_entity,
            copy.deepcopy(binder_entity),
        ]
        eff_decoy_gf = decoy_n523_glycoform if decoy_n523_glycoform is not None else glycoform
        if eff_decoy_gf is not None:
            decoy_chains.append(
                {
                    "type": "glycan",
                    "anchor_chain": "A",
                    "anchor_res_1based": int(decoy_n523_anchor_res_1based),
                    "glycoform": str(eff_decoy_gf),
                }
            )
        states.append(
            {
                "name": "decoy_n523",
                "weight": -1.0,
                "lazy": True,
                "chains": decoy_chains,
            }
        )
    if include_apo:
        states.append(
            {
                "name": "apo",
                "weight": 0.0,
                "lazy": True,
                "is_apo": True,
                "bucket": int(apo_bucket),
                "chains": [
                    {"type": "protein", "id": "A", "mutable": True, "protomer": "B"},
                ],
            }
        )
    return states


def build_states_from_config(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve `1..N` StateSpec list from explicit `states`, `oligo`, or `target_*` + `glycoform`."""
    from .structure import assert_target_cut_scar_clean

    assert_target_cut_scar_clean(cfg)
    if cfg.get("states"):
        return copy.deepcopy(list(cfg["states"]))
    if cfg.get("oligo"):
        return _parse_oligo_states(str(cfg["oligo"]))
    t_seq = resolve_target_seq(cfg)
    if t_seq:
        n_pos = int(
            cfg["target_n_pos"]
            if cfg.get("target_n_pos") is not None
            else cfg.get("target_n624_1based", 51)
        )
        return build_glyco_delta_states(
            target_seq=t_seq,
            anchor_res_1based=n_pos,
            glycoform=cfg.get("glycoform"),
            target_msa_json=cfg.get("target_msa_json"),
            include_bare=bool(cfg.get("include_bare", True)),
            include_apo=bool(cfg.get("include_apo", False)),
            apo_bucket=int(cfg.get("apo_bucket", 256)),
            decoy_n523_seq=cfg.get("decoy_n523_seq"),
            decoy_n523_anchor_res_1based=int(cfg.get("decoy_n523_n_pos", 51)),
            decoy_n523_glycoform=cfg.get("decoy_n523_glycoform"),
        )
    return [
        {
            "name": "monomer",
            "weight": 1.0,
            "chains": [{"type": "protein", "id": "A", "mutable": True}],
        }
    ]
