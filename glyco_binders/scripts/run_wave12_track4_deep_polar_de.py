#!/usr/bin/env python3
"""Wave 12 Track 4: Deep-Polar-DE (Cut-Scar-Mitigated Sushi 4-5 + Rosetta Polar Energy & 0 BUNS_gly_OH).

Runs true marginal-gain plateau-driven AF3 directed evolution across 4 bound-verified,
cut-scar-clean metal-free diverse seeds (`0` fold-class bans):
  1. `T4C_A2_step26`     (`alpha/beta`, `126 aa, 0/0/0`, promoted Option A lead)
  2. `T4D_A2_step20`     (`alpha/beta`, `126 aa, 0/0/0`, Option A variant)
  3. `T4E_T1_v2_rescued` (`high-HB`, `140 aa, 0/0/0`, Track 1 rescued lead)
  4. `T4F_T2_seed2_beta` (`all-beta`, `125 aa, 0/0/0`, Track 2 all-beta lead)
Optional unbound composite redesign seeds (`T4A_comp029_m02`, `T4B_comp025_rd02`)
remain gated behind `--allow-unbound-seeds`.

Target & anti-trap physics:
  - Cut-scar-mitigated `Sushi 4-5 (549..726)` `8x SER` (`L564S, I569S, F572S, Y573S,
    Y623S, Y699S, Y700S, V726S`), `N599/N624` (`NGT`) at 1-based pos `51`, all 4 native
    disulfides intact, and `100%` `W10-05` unpaired-MSA masking across mutated columns.
  - Mandatory `structure.assert_target_cut_scar_clean(cfg)` preflight gate before Step 0.
  - Strictly isolated `binder <-> glycan` polar interface energy via Rosetta 2021.16 `-include_sugars`
    (`dE_polar_gly` + `fa_rep_if_gly`), directional `BUNS_gly_OH`, binder pocket `BUNS_prot`,
    apo/holo 1st-shell pocket symmetry-aware SC RMSD guard, gated Sushi4 anchor BSA,
    `W11-32` core-stem hard veto, `W11-51` Step-0 preflight, and true marginal-gain plateau.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import mcmc, polar_energy, predictor, proposals, structure  # noqa: E402
from af3_hall.config import build_states_from_config, load_config  # noqa: E402

DEFAULT_BASE_CONFIG = REPO_ROOT / "glyco_binders" / "configs" / "wave11_phase2_pilot_v2.yaml"
DEFAULT_LOCAL_FASTA = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_mature.fasta"
DEFAULT_LOCAL_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "sushi4_5_549_726_8ser_unpaired_msa.json"
DEFAULT_LOCAL_FULL_BARE_CIF = REPO_ROOT / "colab" / "inputs" / "full_bare_model.cif"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_track4_deep_polar_de")
DEFAULT_ROSETTA_BIN = Path(polar_energy.DEFAULT_ROSETTA_SCORE_BIN)

# 4 bound-verified diverse seeds (`T4C..T4F`, zero fold-class bans); unbound experimental seeds gated behind `--allow-unbound-seeds`.
TRACK4_SEEDS: dict[str, dict[str, Any]] = {
    "T4C_A2_step26": {
        "slot_id": "T4C_A2_step26",
        "bound_verified": True,
        "fold_class": "alpha_beta",
        "source": "wave11_optionA_final_val/A2_step26",
        "seed": 20261243,
        "sequence": (
            "AKKIALVLTADATRAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVANSDW"
            "AEAVTATVLSLKGDGAIVFGNWGGSAAIVAQLRAAGIATIRISDEDTDAQVRAKVDALIAQIE"
        ),
        "note": "Slot #1 promoted bound Option A lead A2_step26 (126 aa, alpha/beta, 0/0/0, 5/5 strict stereo, 0 full994 clashes)",
    },
    "T4D_A2_step20": {
        "slot_id": "T4D_A2_step20",
        "bound_verified": True,
        "fold_class": "alpha_beta",
        "source": "wave11_optionA/A2_step20",
        "seed": 20261244,
        "sequence": (
            "AKKIALVLTADATRAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVANSDW"
            "AEAVTATVLSLKGDGAIVFGNWGGSAAIVAKLRAAGIATIRISSEDTDAQVRAKVDALIAQIE"
        ),
        "note": "Bound Option A step-20 variant (126 aa, alpha/beta, 0/0/0)",
    },
    "T4E_T1_v2_rescued": {
        "slot_id": "T4E_T1_v2_rescued",
        "bound_verified": True,
        "fold_class": "high_hb",
        "source": "wave12_track1/T1_v2_rescued",
        "seed": 20261245,
        "sequence": (
            "MKVLLVVLGAGEVGTDNAIKFLDKNLDDVKAVLLVNRDSATLAAAKRTIEARYSDLDIHTYQA"
            "DYRDAAQREALVKYIIDLAKKYKVDEILVFDANRKHARDREQYEAGLAASKTALKTEAAKYNV"
            "KVEYTEVTAASLAA"
        ),
        "note": "Bound Track 1 high-HB rescued lead (140 aa, high-HB, 0/0/0)",
    },
    "T4F_T2_seed2_beta": {
        "slot_id": "T4F_T2_seed2_beta",
        "bound_verified": True,
        "fold_class": "all_beta",
        "source": "wave12_track2/T2_seed2_beta",
        "seed": 20261246,
        "sequence": (
            "AADTLTVSAVTGTHDRATQTITLTVTATATDAAGQAVDLTLTWEYREWNGAWLSAAGQSYVLS"
            "ADTSATNVASGTAVTFTLVLDSTLIDGNYRFRAVVTATNAAGQTTTKTSADISVGEIYAAAA"
        ),
        "note": "Bound Track 2 all-beta lead (125 aa, all-beta, 0/0/0)",
    },
    "T4A_comp029_m02": {
        "slot_id": "T4A_comp029_m02",
        "bound_verified": False,
        "fold_class": "alpha_bundle",
        "source": "comp1/optc_composite_029_m02",
        "seed": 20261241,
        "sequence": (
            "MEQVEYIKKLEEEYKKTLTEEEQVTFTRFVNFFIELLEQNKHVHFSKEELKLLMDSLDYIVRE"
            "DAEASELLTKSIEAYKQEKYDEAIAYLQELERKHSQYSFLAGTLINLIEEVKKKKQ"
        ),
        "note": "Unbound Composite RFD4 gem 029_m02 (119 aa; gated behind --allow-unbound-seeds)",
    },
    "T4B_comp025_rd02": {
        "slot_id": "T4B_comp025_rd02",
        "bound_verified": False,
        "fold_class": "alpha_bundle",
        "source": "wave12_comp1_redesign/optc_composite_025_rd02",
        "seed": 20261242,
        "sequence": (
            "SLSEKLEEMRKKSKAVKDWKYLLLMLAYDHYTKKYYVSAYGFETLEEALEYLEVLKELLKTER"
            "VGSTLLRAAIIKMSTEEIKKIMKQFSDWESRKWFDTLEEAQAFFDELVAKGELVYYEEY"
        ),
        "note": "Unbound Composite redesign 025_rd02 (122 aa; gated behind --allow-unbound-seeds)",
    },
}


def resolve_track4_slots(
    slots: Sequence[str] | None = None,
    *,
    allow_unbound_seeds: bool = False,
) -> list[str]:
    """Resolve active Track 4 slots (`T4C_A2_step26` primary; unbound seeds require `allow_unbound_seeds=True`)."""
    if slots is None:
        if allow_unbound_seeds:
            return list(TRACK4_SEEDS.keys())
        return [sid for sid, meta in TRACK4_SEEDS.items() if bool(meta.get("bound_verified", False))]

    out: list[str] = []
    unbound_requested: list[str] = []
    for sid in slots:
        if sid not in TRACK4_SEEDS:
            raise ValueError(f"Unknown Track 4 slot {sid!r}; expected one of {sorted(TRACK4_SEEDS)}")
        if not bool(TRACK4_SEEDS[sid].get("bound_verified", False)) and not allow_unbound_seeds:
            unbound_requested.append(sid)
        out.append(sid)
    if unbound_requested:
        raise ValueError(
            f"Unbound/experimental Track 4 seed(s) {unbound_requested} require --allow-unbound-seeds"
        )
    return out


def build_track4_slot_config(
    slot_id: str,
    *,
    base_config_path: Path = DEFAULT_BASE_CONFIG,
    run_dir: Path = DEFAULT_RUN_DIR,
    rosetta_bin: Path = DEFAULT_ROSETTA_BIN,
    full_bare_cif: Path | None = None,
    max_steps: int = 250,
    min_steps: int = 0,
    plateau_patience: int = 45,
    plateau_min_delta: float = 0.05,
    seq_override: str | None = None,
) -> dict[str, Any]:
    """Build complete Deep-Polar-DE hallucination config for one Track 4 slot on cut-scar-free Sushi 4-5."""
    if slot_id not in TRACK4_SEEDS:
        raise ValueError(f"Unknown Track 4 slot {slot_id!r}; expected one of {sorted(TRACK4_SEEDS)}")
    meta = TRACK4_SEEDS[slot_id]
    seq = str(seq_override or meta["sequence"]).strip().upper()
    proposals.validate_binder_seq(seq, slot_id, exclude_aa="CP", forbid_sequon=True)

    if not DEFAULT_LOCAL_FASTA.exists():
        raise FileNotFoundError(f"Cut-scar-mitigated Sushi 4-5 FASTA missing: {DEFAULT_LOCAL_FASTA}")
    if not DEFAULT_LOCAL_MSA_JSON.exists():
        raise FileNotFoundError(f"W10-05 masked Sushi 4-5 MSA missing: {DEFAULT_LOCAL_MSA_JSON}")

    cfg = load_config(base_config_path)
    resolved_fb_cif: Path | None = None
    if full_bare_cif is not None and Path(full_bare_cif).exists():
        resolved_fb_cif = Path(full_bare_cif)
    elif cfg.get("full_bare_steric_cif") and Path(str(cfg["full_bare_steric_cif"])).exists():
        resolved_fb_cif = Path(str(cfg["full_bare_steric_cif"]))
    elif DEFAULT_LOCAL_FULL_BARE_CIF.exists():
        resolved_fb_cif = DEFAULT_LOCAL_FULL_BARE_CIF
    else:
        raise FileNotFoundError("full_bare_model.cif is required for Track 4 cut-scar and steric gating")

    slot_dir = run_dir / slot_id
    cfg.update(
        {
            "job": slot_id,
            "out_dir": str(slot_dir),
            "log_dir": str(slot_dir),
            "tmp_root": str(slot_dir / "tmp"),
            # Cut-scar-mitigated Sushi 4-5 (549..726) + W10-05 MSA masking + intact N599/N624 sequon at pos 51
            # Align FullBareStericMap strictly on rigid folded Sushi 4 (549..614 = 66 aa, local 1..66) while
            # excluding the entire 549..726 crop (avoiding disordered loop 630..669 & S4-S5 hinge)!
            "target_fasta": str(DEFAULT_LOCAL_FASTA),
            "target_msa_json": str(DEFAULT_LOCAL_MSA_JSON),
            "target_crop_range": [549, 726],
            "target_n_pos": 51,
            "target_n624_1based": 51,
            "sushi4_res_range": [1, 66],
            "full_bare_steric_cif": str(resolved_fb_cif),
            "full_bare_s4_range": [549, 614],
            "full_bare_exclude_ranges": [[549, 726]],
            "full_bare_pred_s4_range": [1, 66],
            "binder_seq": seq,
            "seed": int(meta["seed"]),
            # Deep-Polar-DE physics objective (raw-AF3 calibrated bounded fa_rep brake + zero double-counting)
            "deep_polar_de_enabled": True,
            "w5_rmsd_core": 0.0,
            "w_polar_gly_energy": 0.80,
            "polar_gly_energy_scale": 12.0,
            "w_buns_gly_oh": 0.25,
            "w_buns_prot_pocket": 0.15,
            "buns_prot_pocket_cutoff_A": 5.0,
            "include_apo": True,
            "w_apo_holo_pocket_sc_rmsd": 0.45,
            "apo_holo_pocket_sc_rmsd_max": 1.0,
            "apo_holo_pocket_cutoff_A": 5.0,
            "w_buried_unsat_oh": 0.0,
            "w_protein_iptm_pen": 0.0,
            "w_fa_rep_if_gly": 0.15,
            "fa_rep_if_gly_free": 40.0,
            "fa_rep_if_gly_scale": 50.0,
            "fa_rep_if_gly_cap": 0.60,
            "w_bsa_prot_anchor": 0.40,
            "bsa_prot_anchor_min": 450.0,
            "bsa_prot_anchor_max": 850.0,
            "bsa_prot_anchor_min_c45": 8,
            "polar_energy_rosetta_bin": str(rosetta_bin),
            "polar_energy_fail_loud": True,
            # 1st + 2nd shell buttress mutability
            "mask_mode": "interface",
            "interface_dist": 8.0,
            # Option A all-sugar CH-pi + W11-32 core-stem hard stereo veto
            "d0_glycan": 4.0,
            "burial_mode": "top2_nonroot",
            "f_bur_gly_target": 0.55,
            "w_ch_pi": 0.25,
            "ch_pi_cap": 3,
            "ch_pi_target_chains": None,
            "glycan_sub_epitope_chains": None,
            "ch_pi_trp_tyr_only": True,
            "hard_reject_stereo_hack": True,
            "glyco_hard_fail_loss": 1000000.0,
            # True marginal-gain plateau stopping + W11-51 hard Step-0 preflight gate & calibrated refinement T
            "preflight_step0_min_c45": 5,
            "preflight_step0_max_full_bare": 0,
            "plateau_enabled": True,
            "min_steps": int(min_steps),
            "plateau_patience": int(plateau_patience),
            "plateau_min_delta": float(plateau_min_delta),
            "max_zero_improve_steps": 8,
            "min_improvements_for_plateau": 5,
            "plateau_improve_window": 5,
            "plateau_marginal_gain": 0.035,
            "plateau_min_distinct_seeds": 2,
            "plateau_tail_patience": 6,
            "max_no_improve_steps": 18,
            "seed_rotate_interval": 12,
            "max_steps": int(max_steps),
            "steps": int(max_steps),
            "T_init": 0.06,
            "T_final": 0.02,
            "t_min": 0.02,
            "half_life": 45.0,
            "temp_schedule": "exp",
            # Strict 0/0/0 sequence hygiene
            "exclude_aa": "CP",
            "forbid_sequon": True,
            "buckets": [256, 384, 512],
        }
    )
    structure.assert_target_cut_scar_clean(cfg)
    return cfg


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Strict zero-GPU preflight verifying Track 4 cut-scar-free target, seeds, anti-trap gates, and plateau settings."""
    eff_slots = resolve_track4_slots(
        getattr(args, "slots", None),
        allow_unbound_seeds=bool(getattr(args, "allow_unbound_seeds", False)),
    )
    slots_rep: list[dict[str, Any]] = []
    cut_scar_rep: dict[str, Any] = {}
    fb_arg = getattr(args, "full_bare_cif", None)
    for sid in eff_slots:
        cfg = build_track4_slot_config(
            sid,
            base_config_path=args.base_config,
            run_dir=args.run_dir,
            rosetta_bin=args.rosetta_bin,
            full_bare_cif=fb_arg,
            max_steps=args.max_steps,
            min_steps=args.min_steps,
            plateau_patience=args.plateau_patience,
        )
        seq = str(cfg["binder_seq"])
        proposals.validate_binder_seq(seq, sid, exclude_aa="CP", forbid_sequon=True)
        cut_scar_rep = structure.assert_target_cut_scar_clean(cfg)
        states = build_states_from_config(cfg)
        assert [s["name"] for s in states] == ["glyco", "bare", "apo"]
        target_chains = [c for c in states[0]["chains"] if c.get("id") == "A"]
        assert len(target_chains) == 1 and len(str(target_chains[0]["sequence"])) == 178
        assert int(cfg["target_n_pos"]) == 51
        assert list(cfg["target_crop_range"]) == [549, 726]
        assert list(cfg["full_bare_s4_range"]) == [549, 614]
        assert list(cfg["full_bare_pred_s4_range"]) == [1, 66]
        assert [list(r) for r in cfg["full_bare_exclude_ranges"]] == [[549, 726]]
        assert list(cfg["sushi4_res_range"]) == [1, 66]
        assert float(cfg["w5_rmsd_core"]) == 0.0
        assert cfg["buckets"] == [256, 384, 512]
        assert cfg["deep_polar_de_enabled"] is True
        assert float(cfg["interface_dist"]) == 8.0
        assert cfg["hard_reject_stereo_hack"] is True
        assert cfg["plateau_enabled"] is True and int(cfg["max_steps"]) == int(args.max_steps)
        assert int(cfg["max_zero_improve_steps"]) == 8
        assert int(cfg["min_improvements_for_plateau"]) == 5
        assert int(cfg["plateau_improve_window"]) == 5
        assert float(cfg["plateau_marginal_gain"]) == 0.035
        assert int(cfg["plateau_min_distinct_seeds"]) == 2
        assert int(cfg["plateau_tail_patience"]) == 6
        assert int(cfg["max_no_improve_steps"]) == 18
        assert int(cfg["seed_rotate_interval"]) == 12
        assert float(cfg["T_init"]) == 0.06 and float(cfg["T_final"]) == 0.02 and float(cfg["half_life"]) == 45.0
        assert int(cfg["preflight_step0_min_c45"]) == 5 and int(cfg["preflight_step0_max_full_bare"]) == 0
        assert int(cfg["bsa_prot_anchor_min_c45"]) == 8
        assert float(cfg["bsa_prot_anchor_min"]) == 450.0 and float(cfg["bsa_prot_anchor_max"]) == 850.0
        assert float(cfg["w_buns_prot_pocket"]) == 0.15
        assert bool(cfg["include_apo"]) is True
        assert float(cfg["w_apo_holo_pocket_sc_rmsd"]) == 0.45 and float(cfg["apo_holo_pocket_sc_rmsd_max"]) == 1.0
        assert float(cfg["w_protein_iptm_pen"]) == 0.0 and float(cfg["w_buried_unsat_oh"]) == 0.0
        assert float(cfg["fa_rep_if_gly_free"]) == 40.0 and float(cfg["fa_rep_if_gly_cap"]) == 0.60
        af3_tokens = 178 + len(seq) + 146
        assert af3_tokens <= 512, f"AF3 token budget {af3_tokens} exceeds 512 bucket"
        slots_rep.append(
            {
                "slot_id": sid,
                "bound_verified": bool(TRACK4_SEEDS[sid]["bound_verified"]),
                "fold_class": str(TRACK4_SEEDS[sid].get("fold_class", "unknown")),
                "binder_len": len(seq),
                "af3_tokens": af3_tokens,
                "hygiene_000": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                "seed": int(cfg["seed"]),
                "interface_dist": float(cfg["interface_dist"]),
                "max_steps": int(cfg["max_steps"]),
                "plateau_tail_patience": int(cfg["plateau_tail_patience"]),
            }
        )

    fb_cif = fb_arg if (fb_arg is not None and fb_arg.exists()) else DEFAULT_LOCAL_FULL_BARE_CIF
    fb_atoms = 0
    s4_ca_count = 0
    if fb_cif.exists():
        smap = structure.load_full_bare_steric_map(fb_cif, s4_range=(549, 614), exclude_ranges=((549, 726),))
        fb_atoms = len(smap.domain_heavy_xyz)
        s4_ca_count = len(smap.s4_ca)
        assert s4_ca_count == 66

    return {
        "status": "WAVE12_TRACK4_DEEP_POLAR_DRY_CHECK_PASS",
        "n_slots": len(slots_rep),
        "allow_unbound_seeds": bool(getattr(args, "allow_unbound_seeds", False)),
        "rosetta_bin_present_on_host": args.rosetta_bin.exists(),
        "rosetta_bin": str(args.rosetta_bin),
        "target_fasta": str(DEFAULT_LOCAL_FASTA),
        "target_msa_json": str(DEFAULT_LOCAL_MSA_JSON),
        "target_crop_range": [549, 726],
        "full_bare_s4_range": [549, 614],
        "full_bare_pred_s4_range": [1, 66],
        "sushi4_res_range": [1, 66],
        "w5_rmsd_core": 0.0,
        "cut_scar_preflight": cut_scar_rep,
        "full_bare_s4_ca_count": s4_ca_count,
        "full_bare_domain_atoms": fb_atoms,
        "buckets": [256, 384, 512],
        "temperature_schedule": {"T_init": 0.06, "T_final": 0.02, "half_life": 45.0},
        "marginal_gain_plateau": {
            "max_zero_improve_steps": 8,
            "min_improvements_for_plateau": 5,
            "plateau_improve_window": 5,
            "plateau_marginal_gain": 0.035,
            "plateau_min_distinct_seeds": 2,
            "plateau_tail_patience": 6,
            "max_no_improve_steps": 18,
            "seed_rotate_interval": 12,
        },
        "preflight_step0": {"min_c45": 5, "max_full_bare": 0},
        "polar_weights": {
            "w_polar_gly_energy": 0.80,
            "polar_gly_energy_scale": 12.0,
            "w_buns_gly_oh": 0.25,
            "w_buns_prot_pocket": 0.15,
            "w_apo_holo_pocket_sc_rmsd": 0.45,
            "apo_holo_pocket_sc_rmsd_max": 1.0,
            "w_buried_unsat_oh": 0.0,
            "w_protein_iptm_pen": 0.0,
            "w_fa_rep_if_gly": 0.15,
            "fa_rep_if_gly_free": 40.0,
            "fa_rep_if_gly_scale": 50.0,
            "fa_rep_if_gly_cap": 0.60,
            "w_bsa_prot_anchor": 0.40,
            "bsa_prot_anchor_min_c45": 8,
            "bsa_prot_anchor_band_A2": [450.0, 850.0],
        },
        "slots": slots_rep,
    }


def run_track4(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Track 4 Deep-Polar-DE slots sequentially on one shared AF3HotRunner."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if not args.rosetta_bin.exists():
        raise FileNotFoundError(f"Rosetta score_jd2 binary required for Deep-Polar-DE not found at {args.rosetta_bin}")

    eff_slots = resolve_track4_slots(
        getattr(args, "slots", None),
        allow_unbound_seeds=bool(getattr(args, "allow_unbound_seeds", False)),
    )
    first_cfg = build_track4_slot_config(
        eff_slots[0],
        base_config_path=args.base_config,
        run_dir=args.run_dir,
        rosetta_bin=args.rosetta_bin,
        full_bare_cif=args.full_bare_cif,
        max_steps=args.max_steps,
        min_steps=args.min_steps,
        plateau_patience=args.plateau_patience,
    )
    structure.assert_target_cut_scar_clean(first_cfg)
    runner = predictor.AF3HotRunner(
        model_dir=first_cfg["model_dir"],
        jax_cache_dir=str(args.jax_cache_dir),
        num_recycles=int(first_cfg.get("num_recycles", 3)),
        num_diffusion_samples=1,
        buckets=tuple(int(b) for b in first_cfg.get("buckets", [256, 384, 512])),
        flash_attention="triton",
    )
    results: dict[str, Any] = {}
    try:
        for sid in eff_slots:
            slot_dir = args.run_dir / sid
            done_f = slot_dir / ".done_af3_hall"
            if done_f.exists() and not args.force:
                results[sid] = {"status": "SKIPPED_DONE"}
                continue
            cfg = build_track4_slot_config(
                sid,
                base_config_path=args.base_config,
                run_dir=args.run_dir,
                rosetta_bin=args.rosetta_bin,
                full_bare_cif=args.full_bare_cif,
                max_steps=args.max_steps,
                min_steps=args.min_steps,
                plateau_patience=args.plateau_patience,
            )
            mcmc.run(cfg, runner=runner)
            bs_p = slot_dir / "best_summary.json"
            stop_st = json.loads(bs_p.read_text(encoding="utf-8")).get("stop_status", "DONE") if bs_p.exists() else "DONE"
            results[sid] = {"status": stop_st, "out_dir": str(slot_dir)}
    finally:
        del runner
        gc.collect()

    completed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summary = {"completed_utc": completed_utc, "elapsed_s": round(time.time() - t0_all, 1), "slots": results}
    (args.run_dir / "track4_deep_polar_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.run_dir / ".done_wave12_track4_deep_polar_de").write_text(completed_utc + "\n", encoding="utf-8")
    print(f"WAVE12_TRACK4_DEEP_POLAR_DONE elapsed_s={summary['elapsed_s']}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Track 4: Deep-Polar-DE Directed Evolution.")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--slots", nargs="+", default=None)
    ap.add_argument("--allow-unbound-seeds", action="store_true", default=False)
    ap.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--rosetta-bin", type=Path, default=DEFAULT_ROSETTA_BIN)
    ap.add_argument("--full-bare-cif", type=Path, default=Path("<DATA_ROOT>/pd/runs/2026-11-20_factorC_predict/af3/full_bare/full_bare_model.cif"))
    ap.add_argument("--jax-cache-dir", type=str, default="<DATA_ROOT>/tmp/jax_cache_af3")
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--min-steps", type=int, default=0)
    ap.add_argument("--plateau-patience", type=int, default=45)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    run_track4(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
