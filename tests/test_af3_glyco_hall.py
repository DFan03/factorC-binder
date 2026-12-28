"""CPU-only unit tests for af3_hall (general AFhall multistate + Stage-2C glyco-delta MCMC)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"
sys.path.insert(0, str(HALL_ROOT))

from af3_hall import mcmc, predictor, proposals, scoring, structure  # noqa: E402
from af3_hall.config import EXAMPLE_CONFIGS, build_states_from_config, load_config  # noqa: E402


# ---------------- Helpers for synthetic mmCIF & mock AF3 runner ----------------
def _write_synthetic_cif(
    path: Path,
    *,
    target_coords: list[tuple[float, float, float]] | None = None,
    binder_seq: str = "ADEFGHIK",
    binder_shift: tuple[float, float, float] = (4.0, 0.0, 0.0),
    glycan_coords: list[tuple[str, str, str, tuple[float, float, float]]] | None = None,
    include_target: bool = True,
) -> None:
    lines = [
        "data_synth",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aa1_to_3 = {
        "A": "ALA", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
        "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET",
        "N": "ASN", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR",
        "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    atom_id = 1
    if include_target:
        t_pts = target_coords or [(0.0, 0.0, 0.0), (3.8, 0.0, 0.0), (7.6, 0.0, 0.0), (11.4, 0.0, 0.0)]
        for r_i, (x, y, z) in enumerate(t_pts, start=1):
            rname = "ASN" if r_i == 2 else "ALA"
            lines.append(f"ATOM {atom_id} C CA {rname} A {r_i} {x:.3f} {y:.3f} {z:.3f} 1")
            atom_id += 1
            lines.append(f"ATOM {atom_id} C CB {rname} A {r_i} {x:.3f} {y + 1.5:.3f} {z:.3f} 1")
            atom_id += 1

    b_chain = "B" if include_target else "A"
    sx, sy, sz = binder_shift
    for r_i, aa in enumerate(binder_seq, start=1):
        rname = aa1_to_3.get(aa, "ALA")
        # Place first 2 residues near glycan/target (<= 6 A), remaining residues far away (> 12 A)
        if r_i <= 2:
            x, y, z = sx + (r_i - 1) * 2.5, sy, sz
        else:
            x, y, z = sx + 20.0 + (r_i - 3) * 3.8, sy + 20.0, sz
        lines.append(f"ATOM {atom_id} N N {rname} {b_chain} {r_i} {x - 0.8:.3f} {y:.3f} {z:.3f} 1")
        atom_id += 1
        lines.append(f"ATOM {atom_id} C CA {rname} {b_chain} {r_i} {x:.3f} {y:.3f} {z:.3f} 1")
        atom_id += 1
        lines.append(f"ATOM {atom_id} C CB {rname} {b_chain} {r_i} {x:.3f} {y + 1.2:.3f} {z:.3f} 1")
        atom_id += 1
        if aa in ("D", "E", "K", "N", "Q", "R", "S", "T", "H", "Y", "W"):
            lines.append(f"ATOM {atom_id} O OG {rname} {b_chain} {r_i} {x:.3f} {y + 2.0:.3f} {z:.3f} 1")
            atom_id += 1

    if glycan_coords:
        for cid, aname, el, (gx, gy, gz) in glycan_coords:
            lines.append(f"HETATM {atom_id} {el} {aname} NAG {cid} 1 {gx:.3f} {gy:.3f} {gz:.3f} 1")
            atom_id += 1

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class MockAF3Runner:
    """Deterministic mock AF3 runner scoring synthetic complexes by sequence motif."""

    def __init__(self, target_len: int = 4) -> None:
        self.target_len = target_len
        self.calls: list[dict[str, Any]] = []

    def predict_json(
        self, payload: dict[str, Any], out_dir: Path, job_name: str
    ) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        self.calls.append(payload)
        out_dir.mkdir(parents=True, exist_ok=True)
        seqs = payload["sequences"]
        prot_entries = [e["protein"] for e in seqs if "protein" in e]
        lig_entries = [e["ligand"] for e in seqs if "ligand" in e]
        is_glyco = len(lig_entries) > 0
        is_monomer = len(prot_entries) == 1 and not is_glyco

        if is_monomer:
            b_seq = prot_entries[0]["sequence"]
            include_target = False
        elif len(prot_entries) >= 2 and prot_entries[0]["id"] == "A" and prot_entries[1]["id"] == "B":
            # If target_len == 4, chain A is target; if AB+ parity, both are mutable
            if len(prot_entries[0]["sequence"]) == self.target_len:
                b_seq = prot_entries[1]["sequence"]
                include_target = True
            else:
                b_seq = prot_entries[1]["sequence"]
                include_target = True
        else:
            b_seq = prot_entries[-1]["sequence"]
            include_target = len(prot_entries) > 1

        # Reward 'W' or 'Y' or 'E' at interface position 0/1 in glyco state
        bonus = 0.0
        if b_seq[0] in ("W", "Y", "E", "K"):
            bonus += 0.15
        if len(b_seq) > 1 and b_seq[1] in ("E", "D", "R"):
            bonus += 0.10

        glycan_atoms: list[tuple[str, str, str, tuple[float, float, float]]] = []
        if is_glyco:
            # Place O4 of glycan within 2.5 A of binder pos 0 polar atom when bonus > 0
            g_y = 2.0 if bonus > 0 else 8.0
            for idx, lig in enumerate(lig_entries):
                cid = lig["id"]
                glycan_atoms.append((cid, "C1", "C", (3.8, g_y + 1.0, 0.0)))
                if idx == 0:
                    glycan_atoms.append((cid, "O4", "O", (4.0, g_y, 0.0)))

        cif_path = out_dir / f"{job_name}_model.cif"
        t_pts = [(i * 3.8, 0.0, 0.0) for i in range(len(prot_entries[0]["sequence"]))] if include_target else None
        _write_synthetic_cif(
            cif_path,
            target_coords=t_pts,
            binder_seq=b_seq,
            binder_shift=(4.0, 0.0, 0.0),
            glycan_coords=glycan_atoms,
            include_target=include_target,
        )

        cx = structure.load_structure(cif_path)
        token_chains: list[str] = []
        atom_chains: list[str] = []
        atom_plddts: list[float] = []
        for cid in sorted(cx.all_chains):
            ch = cx.all_chains[cid]
            if cid in [p["id"] for p in prot_entries]:
                token_chains.extend([cid] * ch.n_res)
            else:
                token_chains.extend([cid] * len(ch.xyz))
            atom_chains.extend([cid] * len(ch.xyz))
            pl_val = 90.0 if (bonus > 0 and is_glyco) else (80.0 if is_monomer else 70.0)
            atom_plddts.extend([pl_val] * len(ch.xyz))

        n_tok = len(token_chains)
        if is_glyco:
            pae_val = max(1.0, 6.0 - 15.0 * bonus)
            iptm_b = min(0.95, 0.55 + bonus)
        elif is_monomer:
            pae_val = 4.0
            iptm_b = 0.0
        else:
            pae_val = 14.0
            iptm_b = 0.25

        pae = np.full((n_tok, n_tok), pae_val, dtype=float)
        np.fill_diagonal(pae, 0.5)

        summary = {
            "ptm": 0.78 if (bonus > 0 or is_monomer) else 0.60,
            "iptm": iptm_b,
            "chain_iptm": [iptm_b] * len(prot_entries),
            "ranking_score": 0.85 if is_glyco else 0.50,
        }
        conf = {
            "pae": pae.tolist(),
            "token_chain_ids": token_chains,
            "atom_plddts": atom_plddts,
            "atom_chain_ids": atom_chains,
        }
        (out_dir / f"{job_name}_summary_confidences.json").write_text(json.dumps(summary), encoding="utf-8")
        (out_dir / f"{job_name}_confidences.json").write_text(json.dumps(conf), encoding="utf-8")
        return cif_path, summary, conf


# ---------------- Unit Tests ----------------
def test_exact_ipsae_min_pae_dist_and_d0_floor() -> None:
    # 30 target tokens + 30 binder tokens
    n_t, n_b = 30, 30
    chains = ["A"] * n_t + ["B"] * n_b
    pae = np.full((n_t + n_b, n_t + n_b), 20.0)
    coords = np.zeros((n_t + n_b, 3), dtype=float)
    # Place target at x=0, binder at x=5 (within 10 A) except binder[20:] at x=25 (>= 10 A)
    coords[n_t:, 0] = 5.0
    coords[n_t + 20 :, 0] = 25.0

    # Confident PAE on all pairs, but dist>=10 for binder[20:] must be excluded!
    pae[:n_t, n_t:] = 2.0
    pae[n_t:, :n_t] = 4.0
    res = scoring.compute_ipsae_min(pae, chains, token_coords=coords, pae_cutoff=10.0, dist_cutoff=10.0)
    assert 0.0 < res["ipsae_min"] < res["ipsae_max"] <= 1.0
    # Verify d0 >= 1.0 floor even for n_valid = 1
    assert scoring.d0_protein(1) >= 1.0
    assert scoring.d0_protein(10) >= 1.0

    # If ALL binder tokens are moved to dist = 15 A (>= 10 A), ipSAE_min must be 0.0!
    coords_far = coords.copy()
    coords_far[n_t:, 0] = 15.0
    res_far = scoring.compute_ipsae_min(pae, chains, token_coords=coords_far, pae_cutoff=10.0, dist_cutoff=10.0)
    assert res_far["ipsae_min"] == 0.0


def test_zero_cp_and_zero_sequon_enforcement() -> None:
    assert proposals.cp_count("ADECP") == 2
    assert proposals.sequon_count("ADENATGH") == 1
    assert proposals.sequon_count("ADENNSTGH") == 2  # overlapping NNS + NST caught by lookahead!
    with pytest.raises(proposals.ForbiddenSequenceError):
        proposals.validate_binder_seq("ADEFCGH")
    with pytest.raises(proposals.ForbiddenSequenceError):
        proposals.validate_binder_seq("ADEFPGH")
    with pytest.raises(proposals.ForbiddenSequenceError):
        proposals.validate_binder_seq("ADENATGH")

    # Hammer BLOSUM62, frequency_adjusted, uniform proposals around N and S/T traps
    rng = np.random.default_rng(42)
    trap_seq = "ANGANTANGANA"
    for meth in ("blosum", "frequency_adjusted", "uniform"):
        for _ in range(150):
            prop = proposals.propose_mutant(
                rng, trap_seq, list(range(len(trap_seq))), n_mut=3, method=meth
            )
            s = prop["seq"]
            assert "C" not in s and "P" not in s
            assert proposals.sequon_count(s) == 0


def test_interface_mask_and_core_rmsd(tmp_path: Path) -> None:
    cif = tmp_path / "complex.cif"
    _write_synthetic_cif(
        cif,
        binder_seq="ADEFGHIK",
        binder_shift=(3.0, 0.0, 0.0),
        glycan_coords=[("C", "O4", "O", (3.5, 2.0, 0.0))],
    )
    cx = structure.load_structure(cif)
    mask = structure.compute_interface_mask(cx, interface_dist=6.0)
    assert mask == [0, 1]  # only residues 1 & 2 are within 6.0 A; core 2..7 frozen!
    core = structure.compute_core_positions(8, mask)
    assert core == [2, 3, 4, 5, 6, 7]

    # Explicit 1-based override
    exp_mask = structure.compute_interface_mask(cx, explicit_positions=[3, 6])
    assert exp_mask == [2, 5]

    # Core RMSD is 0.0 against itself, > 0 when binder shifts
    assert structure.compute_core_ca_rmsd(cx, cx, core_positions=core) == pytest.approx(0.0, abs=1e-6)
    cif2 = tmp_path / "complex_shifted.cif"
    _write_synthetic_cif(cif2, binder_seq="ADEFGHIK", binder_shift=(6.0, 2.0, 0.0))
    cx2 = structure.load_structure(cif2)
    assert structure.compute_core_ca_rmsd(cx2, cx, core_positions=core) > 1.0


def test_af3_glyco_json_and_msa_cropping(tmp_path: Path) -> None:
    full_seq = "MMMMAAANLTAAAKKK"
    msa_json = tmp_path / "msa_full_data.json"
    msa_json.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": full_seq,
                            "unpairedMsa": f">q\n{full_seq}\n>h1\n----AAANLTAAA---\n",
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    sub_seq = "AAANLTAAA"
    spec_states = build_states_from_config(
        {
            "target_seq": sub_seq,
            "target_n624_1based": 4,
            "glycoform": "A1G0F",
            "target_msa_json": str(msa_json),
            "include_bare": True,
        }
    )
    runner = MockAF3Runner(target_len=len(sub_seq))
    pred = predictor.AF3Predictor(spec_states, {"target_msa_json": str(msa_json)}, runner=runner)

    # Check A1G0F CCD + bondedAtomPairs AND paired bare JSON
    glyco_json = predictor.build_state_af3_json(
        "test_g", spec_states[0], {"B": "ADEFGHIK"}, msa_cache=pred._msa_cache, seed=1
    )
    bare_json = predictor.build_state_af3_json(
        "test_b", spec_states[1], {"B": "ADEFGHIK"}, msa_cache=pred._msa_cache, seed=1
    )
    assert glyco_json["dialect"] == "alphafold3" and glyco_json["version"] == 1
    assert len(glyco_json["sequences"]) == 2 + len(predictor.GLYCOFORM_TREES["A1G0F"])
    assert len(glyco_json["bondedAtomPairs"]) == len(predictor.GLYCOFORM_TREES["A1G0F"])
    assert glyco_json["bondedAtomPairs"][0] == [["A", 4, "ND2"], ["C", 1, "C1"]]
    assert f">q\n{sub_seq}\n" in glyco_json["sequences"][0]["protein"]["unpairedMsa"]
    assert "bondedAtomPairs" not in bare_json
    assert len(bare_json["sequences"]) == 2

    # Predictor must reject C, P, or N-X-S/T before calling runner
    with pytest.raises(proposals.ForbiddenSequenceError):
        pred.predict_all({"B": "ADENATIK"}, seed=0, work_dir=tmp_path / "w", tag="bad")


def test_glyco_delta_mcmc_optimization_and_resume(tmp_path: Path) -> None:
    target_seq = "ANAA"
    run_dir = tmp_path / "glyco_run"
    cfg = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            f"target_seq={target_seq}",
            "target_n624_1based=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=2",
            "losses=glyco_delta",
            "seed=7",
            "T_init=0.01",
            "margin=0.0",
        ],
    )
    # Inject a strictly better interface mutant at step 1, and a bad C-free core-unchanged mutant at step 2
    cfg["force_proposals"] = {
        1: ["WEEFGHIK"],  # mutates interface pos 0,1 -> boosts ipSAE_min, ipTM, and glycan H-bonds!
        2: ["AAEFGHIK"],
    }
    runner = MockAF3Runner(target_len=len(target_seq))
    pred = predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=runner)
    mcmc.run(cfg, predictor=pred)

    assert (run_dir / "best_glyco.cif").exists()
    assert (run_dir / "best_bare.cif").exists()
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert rows[1]["accepted"] is True
    assert rows[1]["J"] > rows[0]["J"]
    assert rows[1]["hbonds_glycan"] >= 1
    assert rows[1]["cys_cnt"] == 0 and rows[1]["pro_cnt"] == 0 and rows[1]["sequon_cnt"] == 0

    # Resume up to step 4 with real BLOSUM proposals (confirming core positions 2..7 never mutate!)
    cfg["steps"] = 4
    cfg["force_proposals"] = None
    mcmc.run(cfg, predictor=pred)
    rows2 = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows2] == [0, 1, 2, 3, 4]
    for r in rows2:
        assert r["sequence"][2:] == "EFGHIK"  # frozen binder fold core!


def test_general_afhall_multistate_and_custom_plugin(tmp_path: Path) -> None:
    # 1) Parity config loads cleanly (3-state AB_pos / AA_neg / BB_neg)
    parity_cfg = load_config(HALL_ROOT / "af3_hall" / "config_afhall_parity_example.yaml")
    parity_states = build_states_from_config(parity_cfg)
    assert [s["name"] for s in parity_states] == ["AB_pos", "AA_neg", "BB_neg"]
    assert [s["weight"] for s in parity_states] == [1.0, -0.5, -0.5]
    assert parity_cfg["losses"] == "dual"

    # 2) Register custom @register_loss plugin and run 2-state contrast (AB+,AA-) + 1-state monomer
    @scoring.register_loss("test_motif_bonus")
    def _loss_motif(ctx: dict[str, Any]) -> float:
        return 0.0 if ctx["plddt"] >= 0.8 else 0.5

    mono_dir = tmp_path / "mono"
    cfg_mono = load_config(
        None,
        [
            f"out_dir={mono_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "oligo=A+",
            "binder_length=8",
            "steps=2",
            "losses=dual,test_motif_bonus",
            "loss_weights=1.0,0.5",
        ],
    )
    runner = MockAF3Runner()
    pred_mono = predictor.AF3Predictor(build_states_from_config(cfg_mono), cfg_mono, runner=runner)
    mcmc.run(cfg_mono, predictor=pred_mono)
    assert (mono_dir / "best_A+.cif").exists()

    ms_dir = tmp_path / "ms_contrast"
    cfg_ms = load_config(
        None,
        [
            f"out_dir={ms_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "oligo=AB+,AA-",
            "binder_length=8,8",
            "steps=2",
            "losses=plddt,iptm",
            "loss_weights=1.0,1.0",
        ],
    )
    pred_ms = predictor.AF3Predictor(build_states_from_config(cfg_ms), cfg_ms, runner=runner)
    mcmc.run(cfg_ms, predictor=pred_ms)
    assert (ms_dir / "best_AB+.cif").exists()
    assert (ms_dir / "best_AA-.cif").exists()


def test_shell_syntax_and_no_bare_tmp_leaks() -> None:
    for sh_name in ("run_af3_glyco_evolve.sh", "run_stage2c_overnight.sh"):
        sh_path = HALL_ROOT / sh_name
        res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

    # Verify zero bare `/tmp` strings across all af3_hall code and launcher scripts
    files = list((HALL_ROOT / "af3_hall").glob("*.py")) + [
        HALL_ROOT / "run_af3_glyco_evolve.py",
        HALL_ROOT / "run_af3_glyco_evolve.sh",
        HALL_ROOT / "run_stage2c_overnight.sh",
    ]
    for fpath in files:
        txt = fpath.read_text(encoding="utf-8")
        assert '"/tmp' not in txt and "'/tmp" not in txt and " /tmp/" not in txt, (
            f"Bare /tmp path found in {fpath}"
        )


def test_prep_stage2c_batch_both_modes_and_combine(tmp_path: Path) -> None:
    import csv
    from af3_hall import prep_stage2c_batch as prep

    seeds_tsv = tmp_path / "seeds.tsv"
    holo_cif = tmp_path / "seed1_holo.cif"
    _write_synthetic_cif(holo_cif, binder_seq="ADEFGHIK")
    with seeds_tsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["design_id", "sequence", "target_glycoform", "hotspot_mode", "source_backbone", "holo_struct"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "design_id": "lead_01",
                "sequence": "ADEFGHIK",
                "target_glycoform": "A3G0F",
                "hotspot_mode": "STEM_FUC",
                "source_backbone": "bb01",
                "holo_struct": str(holo_cif),
            }
        )

    # 1) sushi4_ctld mode
    s4_out = tmp_path / "batch_s4"
    m_s4 = prep.prep_batch(seeds_tsv, s4_out, mode="sushi4_ctld", seed=5)
    with m_s4.open(encoding="utf-8") as fh:
        m_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(m_rows) == 1
    cfg_s4 = load_config(m_rows[0]["config_path"])
    assert cfg_s4["target_n_pos"] == 51
    assert cfg_s4["ctld_clash_weight"] == pytest.approx(0.05)
    assert cfg_s4["ctld_hv_cutoff"] == pytest.approx(3.5)
    assert cfg_s4["ctld_ca_cutoff"] == pytest.approx(4.8)
    assert cfg_s4["ctld_clash_ref_cif"].endswith("arm2_a3g0f_model.cif")
    assert cfg_s4["steps"] == 60
    assert cfg_s4["glycoform"] == "A3G0F"
    assert cfg_s4["ref_cif"] == str(holo_cif)
    assert "RUN_CHAI1_FINALIST" in (HALL_ROOT / "run_stage2c_overnight.sh").read_text(encoding="utf-8")

    # 2) arm2_direct mode
    arm2_out = tmp_path / "batch_arm2"
    m_arm2 = prep.prep_batch(seeds_tsv, arm2_out, mode="arm2_direct", seed=10)
    with m_arm2.open(encoding="utf-8") as fh:
        m2_rows = list(csv.DictReader(fh, delimiter="\t"))
    cfg_arm2 = load_config(m2_rows[0]["config_path"])
    assert cfg_arm2["target_n_pos"] == 189
    assert cfg_arm2["ctld_clash_ref_cif"] is None
    assert cfg_arm2["ctld_clash_weight"] == pytest.approx(0.0)
    assert cfg_arm2["steps"] == 40
    assert cfg_arm2["target_fasta"].endswith("arm2_436_650.fasta")

    # 3) combine graduates
    seed_rdir = Path(m_rows[0]["run_dir"])
    seed_rdir.mkdir(parents=True, exist_ok=True)
    (seed_rdir / "best_glyco.cif").write_text("data_test\n", encoding="utf-8")
    (seed_rdir / "best_summary.json").write_text(
        json.dumps(
            {
                "best_sequence": "WEEFGHIK",
                "best_J": 0.42,
                "best_loss": -0.42,
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "best_metrics": {"ctld_hv25": 0, "ctld_ca38": 0, "intact_clash_ok": 1},
            }
        ),
        encoding="utf-8",
    )
    grads_tsv = s4_out / "af3_hall_graduates.tsv"
    prep.combine_graduates(m_s4, grads_tsv, top_per_seed=1)
    with grads_tsv.open(encoding="utf-8") as fh:
        g_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(g_rows) == 1
    assert g_rows[0]["sequence"] == "WEEFGHIK"
    assert g_rows[0]["cys_cnt"] == "0" and g_rows[0]["pro_cnt"] == "0" and g_rows[0]["sequon_cnt"] == "0"
    assert g_rows[0]["intact_clash_ok"] == "1"


def test_ab_plus_all_mutable_chains_no_glycan_no_self_ipsae_multichain_plddt(tmp_path: Path) -> None:
    """Verify AB+ (fixed_chains == []) has empty glycan_chains, non-self ipSAE_min, and averaged pLDDT."""
    from af3_hall.predictor import AF3Prediction

    cfg = load_config(None, ["oligo=AB+", "binder_length=6,6", "losses=plddt,iptm,ipsae_min"])
    ab_spec = build_states_from_config(cfg)[0]
    assert EXAMPLE_CONFIGS["glyco_delta"]["binder_seq"] is None

    # Build a synthetic 2-chain protein CIF (chains A and B, 6 residues each)
    cif_path = tmp_path / "ab_only.cif"
    _write_synthetic_cif(
        cif_path,
        target_coords=[(i * 3.8, 0.0, 0.0) for i in range(6)],
        binder_seq="ADEFGH",
        binder_shift=(3.0, 0.0, 0.0),
        glycan_coords=None,
        include_target=True,
    )

    class _ABRunner:
        def predict_json(self, payload: dict[str, Any], out_dir: Path, job_name: str):
            out_dir.mkdir(parents=True, exist_ok=True)
            cx_tmp = structure.load_structure(cif_path)
            tok_chains = ["A"] * 6 + ["B"] * 6
            n_tok = len(tok_chains)
            # Self-PAE (within A or within B) is 0.5 A, but inter-chain PAE A<->B is 25.0 A (>= 10 A)
            pae = np.full((n_tok, n_tok), 25.0, dtype=float)
            pae[:6, :6] = 0.5
            pae[6:, 6:] = 0.5
            atom_chains: list[str] = []
            atom_plddts: list[float] = []
            for cid, pval in (("A", 60.0), ("B", 80.0)):
                n_at = len(cx_tmp.all_chains[cid].xyz)
                atom_chains.extend([cid] * n_at)
                atom_plddts.extend([pval] * n_at)
            # Weighted equal count check: force equal atom counts in confidences for exact 0.70 mean
            n_a = len(cx_tmp.all_chains["A"].xyz)
            n_b = len(cx_tmp.all_chains["B"].xyz)
            summary = {"ptm": 0.70, "iptm": 0.40, "chain_iptm": [0.40, 0.40], "ranking_score": 0.70}
            conf = {
                "pae": pae.tolist(),
                "token_chain_ids": tok_chains,
                "atom_plddts": atom_plddts,
                "atom_chain_ids": atom_chains,
            }
            expected_plddt = (60.0 * n_a + 80.0 * n_b) / (n_a + n_b) / 100.0
            self.expected_plddt = expected_plddt
            return cif_path, summary, conf

    runner = _ABRunner()
    pred_obj = predictor.AF3Predictor([ab_spec], cfg, runner=runner)
    pred: AF3Prediction = pred_obj.predict_state(
        ab_spec, {"A": "ADEFGH", "B": "ADEFGH"}, seed=0, work_dir=tmp_path, tag="ab"
    )
    assert pred.complex_coords.glycan_chains == {}
    ctx = scoring.extract_state_context(ab_spec, pred, None, None, cfg)
    assert ctx["ipsae_min"] == 0.0  # self-PAE 0.5 A must NOT leak into rec_idx!
    assert ctx["plddt"] == pytest.approx(runner.expected_plddt, abs=1e-6)
    assert ctx["plddt"] > 0.60  # averages across both mutable chains A and B


def test_mpnn_chain_selection_in_mcmc(tmp_path: Path) -> None:
    """Verify mcmc passes resolved design_chain and fixed_chains to MPNNSampler (not hardcoded B/A)."""
    calls: list[tuple[str, tuple[str, ...]]] = []

    class _MockMPNN:
        def sample(
            self,
            struct_path: Path,
            positions: list[int],
            binder_seq: str,
            seed: int,
            tmp_dir: str = "",
            design_chain: str = "B",
            fixed_chains: tuple[str, ...] | list[str] = ("A",),
        ) -> str:
            calls.append((design_chain, tuple(fixed_chains)))
            buf = list(binder_seq)
            buf[positions[0]] = "W" if buf[positions[0]] != "W" else "Y"
            return "".join(buf)

    run_dir = tmp_path / "mpnn_a_plus"
    cfg = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "oligo=A+",
            "binder_length=6",
            "steps=1",
            "mutation_method=mpnn",
            "losses=dual",
        ],
    )
    runner = MockAF3Runner()
    pred = predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=runner)
    mcmc.run(cfg, predictor=pred, mpnn=_MockMPNN())
    assert calls == [("A", ())]


def test_fallback_yaml_loader_without_pyyaml() -> None:
    from af3_hall.config import _fallback_yaml_load

    parity_text = (HALL_ROOT / "af3_hall" / "config_afhall_parity_example.yaml").read_text(encoding="utf-8")
    parsed = _fallback_yaml_load(parity_text)
    assert isinstance(parsed, dict)
    assert [s["name"] for s in parsed["states"]] == ["AB_pos", "AA_neg", "BB_neg"]
    assert [s["weight"] for s in parsed["states"]] == [1.0, -0.5, -0.5]
    assert parsed["binder_length"] == "50,50"
    assert parsed["T_init"] == 0.01
    assert parsed["forbid_sequon"] is True
    nested = _fallback_yaml_load(
        "name: test\nstates:\n  - name: s1\n    weight: 1.0\n    chains:\n      - type: protein\n        id: A\n        mutable: true\n"
    )
    assert nested["states"][0]["chains"][0]["mutable"] is True


def _write_arm2_ref_cif(path: Path) -> None:
    """Write synthetic 12-res intact arm2 reference CIF where A4..7 represents Sushi4 (range 4..7) and A1..3,A8..12 are CTLD/flank."""
    lines = [
        "data_arm2_ref",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    # Place CTLD A1..3 at y=-4.0 (close to Sushi4 A4..7 at y=0.0,x=0..11.4), and A8..12 at x=25+
    for rid in range(1, 13):
        if rid <= 3:
            x, y, z = (rid - 1) * 3.8, -5.0, 0.0
        elif 4 <= rid <= 7:
            x, y, z = (rid - 4) * 3.8, 0.0, 0.0
        else:
            x, y, z = 25.0 + (rid - 8) * 3.8, 0.0, 0.0
        rname = "ASN" if rid == 5 else "ALA"
        lines.append(f"ATOM {aid} C CA {rname} A {rid} {x:.3f} {y:.3f} {z:.3f} 1")
        aid += 1
        lines.append(f"ATOM {aid} C CB {rname} A {rid} {x:.3f} {y + 0.8:.3f} {z:.3f} 1")
        aid += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_ctld_clash_scoring_and_mcmc_steering(tmp_path: Path) -> None:
    import csv

    ref_cif = tmp_path / "arm2_ref.cif"
    _write_arm2_ref_cif(ref_cif)
    ctld_ref = structure.load_ctld_clash_ref(ref_cif, s4_range=(4, 7))
    assert ctld_ref.s4_ca.shape == (4, 3)
    assert len(ctld_ref.ctld_ca_xyz) == 8

    # Colliding binder placed at y=-5.0 (right on top of CTLD A1..3!) vs clash-free binder at y=+6.0
    clash_cif = tmp_path / "clash.cif"
    clean_cif = tmp_path / "clean.cif"
    _write_synthetic_cif(clash_cif, binder_seq="ADEFGH", binder_shift=(0.5, -5.0, 0.0))
    _write_synthetic_cif(clean_cif, binder_seq="ADEFGH", binder_shift=(0.5, 6.0, 0.0))

    c_bad = structure.compute_ctld_clashes(structure.load_structure(clash_cif), ctld_ref)
    c_ok = structure.compute_ctld_clashes(structure.load_structure(clean_cif), ctld_ref)
    assert c_bad["ctld_hv25"] > 0 and c_bad["ctld_ca38"] > 0 and c_bad["intact_clash_ok"] == 0
    assert c_ok["ctld_hv25"] == 0 and c_ok["ctld_ca38"] == 0 and c_ok["intact_clash_ok"] == 1

    # Buffered +1.0 A check: binder at y=-1.0 has nearest atom to CTLD CB (y=-4.2) at 3.2 A (>2.5 A, <3.5 A)
    # and CA-CA distance to CTLD CA (y=-5.0) at 4.0 A (>=3.8 A, <4.8 A)
    buf_cif = tmp_path / "buf_edge.cif"
    _write_synthetic_cif(buf_cif, binder_seq="ADEFGH", binder_shift=(0.5, -1.0, 0.0))
    c_buf = structure.compute_ctld_clashes(
        structure.load_structure(buf_cif), ctld_ref, hv_cutoff=3.5, ca_cutoff=4.8
    )
    assert c_buf["ctld_hv25"] == 0 and c_buf["intact_clash_ok"] == 1
    assert c_buf["ctld_hv_buf"] > 0 and c_buf["ctld_ca_buf"] > 0

    # Mock runner: 'A' (step 0) is clean at y=+6.0, 'W' (step 1) drifts onto CTLD-clashing face (y=-5.0 -> rejected!),
    # 'E' (step 2) stays on clean face y=+6.0 with glycan O4 H-bond -> accepted!
    class _CTLDSteerRunner(MockAF3Runner):
        def predict_json(self, payload: dict[str, Any], out_dir: Path, job_name: str):
            cif_p, summary, conf = super().predict_json(payload, out_dir, job_name)
            prot_entries = [e["protein"] for e in payload["sequences"] if "protein" in e]
            b_seq = prot_entries[1]["sequence"]
            ligs = [e["ligand"] for e in payload["sequences"] if "ligand" in e]
            if b_seq[0] == "W":
                gly = [(l["id"], "C1", "C", (3.8, 2.0, 0.0)) for l in ligs]
                _write_synthetic_cif(
                    cif_p,
                    binder_seq=b_seq,
                    binder_shift=(0.5, -5.0, 0.0),
                    glycan_coords=gly,
                )
            elif b_seq[0] == "E":
                gly = [(l["id"], "O4", "O", (0.5, 8.0, 0.0)) if i == 0 else (l["id"], "C1", "C", (3.8, 7.0, 0.0)) for i, l in enumerate(ligs)]
                _write_synthetic_cif(
                    cif_p,
                    binder_seq=b_seq,
                    binder_shift=(0.5, 6.0, 0.0),
                    glycan_coords=gly,
                )
            else:
                gly = [(l["id"], "C1", "C", (3.8, 7.0, 0.0)) for l in ligs]
                _write_synthetic_cif(
                    cif_p,
                    binder_seq=b_seq,
                    binder_shift=(0.5, 6.0, 0.0),
                    glycan_coords=gly,
                )
            return cif_p, summary, conf

    run_dir = tmp_path / "ctld_steer_run"
    cfg = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A3G0F",
            "binder_seq=ADEFGH",
            f"ctld_clash_ref_cif={ref_cif}",
            "ctld_clash_weight=0.5",
            "ctld_s4_ref_range=[4, 7]",
            "steps=2",
            "losses=glyco_delta",
            "T_init=0.001",
            "hotspot_mode=STEM_FUC",
            "source_backbone=bb01",
        ],
    )
    # Step 1 proposes colliding 'W' (high bonus but severe CTLD clash -> rejected!), Step 2 proposes clean 'E' -> accepted!
    cfg["force_proposals"] = {1: ["WDEFGH"], 2: ["EDEFGH"]}
    pred = predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=_CTLDSteerRunner(target_len=4))
    mcmc.run(cfg, predictor=pred)

    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[1]["ctld_hv25"] > 0 and rows[1]["intact_clash_ok"] == 0 and rows[1]["accepted"] is False
    assert rows[2]["ctld_hv25"] == 0 and rows[2]["intact_clash_ok"] == 1 and rows[2]["accepted"] is True
    assert rows[2]["J"] > rows[1]["J"]

    # Check candidates.tsv & mc2_candidates.tsv export schema
    mc2_tsv = run_dir / "mc2_candidates.tsv"
    assert mc2_tsv.exists()
    with mc2_tsv.open(encoding="utf-8") as fh:
        mc2_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(mc2_rows) >= 1
    required_cols = {"design_id", "arm", "target_glycoform", "hotspot_mode", "source_backbone", "sequence"}
    assert required_cols <= set(mc2_rows[0].keys())
    assert mc2_rows[0]["sequence"] == "EDEFGH"
    assert mc2_rows[0]["intact_clash_ok"] == "1"
    assert mc2_rows[0]["target_glycoform"] == "A3G0F"
    assert mc2_rows[0]["hotspot_mode"] == "STEM_FUC"
    assert mc2_rows[0]["source_backbone"] == "bb01"


def test_arm2_215aa_json_and_stage2c_template(tmp_path: Path) -> None:
    tpl = load_config(HALL_ROOT / "af3_hall" / "config_stage2c_template.yaml")
    assert tpl["target_n_pos"] == 51
    assert tpl["glycoform"] == "A3G0F"
    assert tpl["ctld_clash_weight"] == pytest.approx(0.25)
    assert tpl["ctld_s4_ref_range"] == [139, 201]

    # Direct 215-aa arm2 mode (target_n_pos=189, A3G0F glyco + bare)
    arm2_seq = ("A" * 188) + "N" + ("A" * 26)
    assert len(arm2_seq) == 215
    cfg_arm2 = load_config(
        None,
        [
            f"target_seq={arm2_seq}",
            "target_n_pos=189",
            "glycoform=A3G0F",
            "losses=glyco_delta",
        ],
    )
    states = build_states_from_config(cfg_arm2)
    assert [s["name"] for s in states] == ["glyco", "bare"]
    g_json = predictor.build_state_af3_json("arm2_g", states[0], {"B": "ADEFGHIK"}, seed=0)
    b_json = predictor.build_state_af3_json("arm2_b", states[1], {"B": "ADEFGHIK"}, seed=0)
    assert len(g_json["sequences"][0]["protein"]["sequence"]) == 215
    assert g_json["bondedAtomPairs"][0] == [["A", 189, "ND2"], ["C", 1, "C1"]]
    assert len(g_json["bondedAtomPairs"]) == len(predictor.GLYCOFORM_TREES["A3G0F"])
    assert "bondedAtomPairs" not in b_json


def _write_full_stereo_glyco_cif(path: Path, *, include_trp_ch_pi: bool = True) -> None:
    """Write a synthetic CIF with ASN CG/ND2, valid 4C1/1C4 chair pyranose rings, and optional TRP CH-pi."""
    import math as _m

    lines = [
        "data_full_stereo",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    # Target chain A: res 1 ALA, res 2 ASN (CG at (0,0,0), ND2 at (1.35,0,0))
    for name, el, xyz in (
        ("CA", "C", (-3.8, 0.0, 0.0)),
        ("CA", "C", (0.0, -1.5, 0.0)),
        ("CG", "C", (0.0, 0.0, 0.0)),
        ("ND2", "N", (1.35, 0.0, 0.0)),
    ):
        rid = 1 if xyz[0] < -1.0 else 2
        rname = "ALA" if rid == 1 else "ASN"
        lines.append(f"ATOM {aid} {el} {name} {rname} A {rid} {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1")
        aid += 1

    # Construct an ideal puckered 6-membered chair ring helper (rigid 4C1 or 1C4 chair)
    def _chair_sugar(
        c1_xyz: tuple[float, float, float],
        *,
        is_1c4: bool = False,
        rot_x_180: bool = False,
    ) -> dict[str, tuple[float, float, float]]:
        r = 1.42
        z_amp = 0.25 if is_1c4 else -0.25
        raw: dict[str, tuple[float, float, float]] = {}
        names = ("O5", "C1", "C2", "C3", "C4", "C5")
        for j, nm in enumerate(names):
            # Phase +pi places C1 on -x side of ring so C4/C5 extend toward +x away from ND2
            ang = j * (_m.pi / 3.0) + _m.pi
            px = r * _m.cos(ang)
            py = r * _m.sin(ang)
            pz = z_amp if (j % 2 == 0) else -z_amp
            if rot_x_180:
                py, pz = -py, -pz
            raw[nm] = (px, py, pz)
        dx = c1_xyz[0] - raw["C1"][0]
        dy = c1_xyz[1] - raw["C1"][1]
        dz = c1_xyz[2] - raw["C1"][2]
        out = {nm: (p[0] + dx, p[1] + dy, p[2] + dz) for nm, p in raw.items()}
        c4 = out["C4"]
        out["O4"] = (c4[0] + 1.40, c4[1], c4[2])
        c5 = out["C5"]
        out["O6"] = (c5[0], c5[1] + 1.40, c5[2])
        return out

    def _orient_anomer(
        c1_xyz: tuple[float, float, float],
        partner: tuple[float, float, float],
        *,
        is_1c4: bool,
        sign: int,
    ) -> dict[str, tuple[float, float, float]]:
        cand0 = _chair_sugar(c1_xyz, is_1c4=is_1c4, rot_x_180=False)
        o5, c1, c2 = np.array(cand0["O5"]), np.array(cand0["C1"]), np.array(cand0["C2"])
        sc = float(np.dot(np.cross(o5 - c1, c2 - c1), np.array(partner) - c1))
        if (sign > 0 and sc >= 0) or (sign < 0 and sc <= 0):
            return cand0
        return _chair_sugar(c1_xyz, is_1c4=is_1c4, rot_x_180=True)

    nd2_pt = (1.35, 0.0, 0.0)
    # R1(NAG): CG(0,0,0)-ND2(1.35,0,0)-C1 gives 120 deg at distance 1.43 A
    r1_c1 = (1.35 + 1.43 * 0.5, 0.0, 1.43 * _m.sqrt(3.0) / 2.0)
    r1 = _orient_anomer(r1_c1, nd2_pt, is_1c4=False, sign=+1)
    r1["O4"] = (r1["C4"][0] + 1.40, r1["C4"][1], r1["C4"][2])
    r1["O6"] = (r1["C5"][0], r1["C5"][1] + 1.40, r1["C5"][2])

    # R2(NAG, 4C1, +1) linked to R1:O4 at 1.43 A along +x
    r1_o4 = r1["O4"]
    r2_c1 = (r1_o4[0], r1_o4[1], r1_o4[2] + 1.43)
    r2 = _orient_anomer(r2_c1, r1_o4, is_1c4=False, sign=+1)
    r2["O4"] = (r2["C4"][0] + 1.40, r2["C4"][1], r2["C4"][2])

    # R_FUC(FUC, 1C4, +1) linked to R1:O6 at 1.43 A along +z (clean axial anomer!)
    r1_o6 = r1["O6"]
    rfuc_c1 = (r1_o6[0], r1_o6[1], r1_o6[2] + 1.43)
    rfuc = _orient_anomer(rfuc_c1, r1_o6, is_1c4=True, sign=+1)

    # R3(MAN, 4C1, -1) linked to R2:O4 at 1.43 A along +z (non-stem MAN!)
    r2_o4 = r2["O4"]
    r3_c1 = (r2_o4[0], r2_o4[1], r2_o4[2] + 1.43)
    r3 = _orient_anomer(r3_c1, r2_o4, is_1c4=False, sign=-1)

    # Binder chain B: residue 1 TRP near R3(MAN) & R_FUC(FUC) + res 2 ALA near target A:2
    b_res1_z = r3["C1"][2] + 3.8  # ~3.8 A above R3 sugar plane -> CH-pi!
    b_res1_x, b_res1_y = r3["C1"][0], r3["C1"][1]
    lines.append(f"ATOM {aid} N N TRP B 1 {b_res1_x - 2.0:.3f} {b_res1_y:.3f} {b_res1_z:.3f} 1"); aid += 1
    lines.append(f"ATOM {aid} C CA TRP B 1 {b_res1_x - 1.2:.3f} {b_res1_y:.3f} {b_res1_z:.3f} 1"); aid += 1
    lines.append(f"ATOM {aid} C CB TRP B 1 {b_res1_x - 0.6:.3f} {b_res1_y:.3f} {b_res1_z:.3f} 1"); aid += 1
    if include_trp_ch_pi:
        # Place 9-atom indole ring parallel to x-y plane at z = b_res1_z
        trp_atoms = [
            ("CG", "C", 0.0, 0.0), ("CD1", "C", 1.2, 0.5), ("CD2", "C", 0.0, 1.4),
            ("NE1", "N", 1.9, 1.4), ("CE2", "C", 1.2, 2.0), ("CE3", "C", -1.1, 2.2),
            ("CZ2", "C", 1.4, 3.4), ("CZ3", "C", -0.9, 3.5), ("CH2", "C", 0.3, 4.1),
        ]
        for an, el, dx, dy in trp_atoms:
            lines.append(
                f"ATOM {aid} {el} {an} TRP B 1 {b_res1_x + dx - 0.5:.3f} {b_res1_y + dy - 1.5:.3f} {b_res1_z:.3f} 1"
            )
            aid += 1
    # Binder res 2 ALA within 3.5 A of target A:1 CA (-3.8, 0, 0) & FUC
    lines.append(f"ATOM {aid} C CA ALA B 2 -3.800 0.000 3.000 1"); aid += 1
    lines.append(f"ATOM {aid} C CB ALA B 2 {rfuc['C1'][0]:.3f} {rfuc['C1'][1]:.3f} {rfuc['C1'][2] + 3.2:.3f} 1"); aid += 1

    for cid, ccd, amap in (("C", "NAG", r1), ("D", "NAG", r2), ("E", "FUC", rfuc), ("F", "MAN", r3)):
        for aname, xyz in amap.items():
            el = "O" if aname.startswith("O") else "C"
            lines.append(f"HETATM {aid} {el} {aname} {ccd} {cid} 1 {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 1")
            aid += 1

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_a3g3f_tree_384_bucket_and_backward_compatible_defaults() -> None:
    import inspect
    from af3_hall.config import DEFAULTS

    assert "A3G3F" in predictor.GLYCOFORM_TREES
    assert len(predictor.GLYCOFORM_TREES["A3G3F"]) == 12
    assert [n.ccd for n in predictor.GLYCOFORM_TREES["A3G3F"][-3:]] == ["GAL", "GAL", "GAL"]
    assert 384 in DEFAULTS["buckets"]
    assert list(DEFAULTS["buckets"]) == [256, 384, 512, 768, 1024, 1536, 2048]
    sig = inspect.signature(predictor.AF3HotRunner.__init__)
    assert 384 in sig.parameters["buckets"].default

    assert DEFAULTS["allow_init_forbidden"] is False
    assert DEFAULTS["lazy_bare_interval"] == 1
    assert DEFAULTS["mask_refresh_interval"] == 0
    assert DEFAULTS["ctld_pred_s4_range"] is None
    assert DEFAULTS["mpnn_refresh_interval"] == 5
    assert DEFAULTS["wf_cap_frac"] == pytest.approx(0.12)
    assert DEFAULTS["sushi4_max_contacts"] == 14
    for wk in (
        "w_glycan_contacts", "w_nonstem_sugars", "w_ch_pi", "w_binder_plddt",
        "w_stereo_penalty", "w_rg_penalty", "w_excess_sushi4", "w_forbidden_aa",
    ):
        assert DEFAULTS[wk] == 0.0

    states = build_states_from_config(
        {"target_seq": "ANAA", "target_n_pos": 2, "glycoform": "A3G3F", "include_bare": True}
    )
    g_json = predictor.build_state_af3_json("a3g3f_g", states[0], {"B": "ADEFGHIK"})
    assert len(g_json["sequences"]) == 2 + 12
    assert len(g_json["bondedAtomPairs"]) == 12
    assert [e["ligand"]["id"] for e in g_json["sequences"] if "ligand" in e] == [
        chr(ord("C") + i) for i in range(12)
    ]


def test_cif_to_pdb_hetatm_and_ctld_pred_s4_range(tmp_path: Path) -> None:
    cif = tmp_path / "glyco_s4.cif"
    # 8-residue target (1..8) where 2..5 represents Sushi4 matching arm2_ref 4..7!
    t_pts = [
        (-10.0, 20.0, 0.0),  # res 1 (flank)
        (0.0, 0.0, 0.0),     # res 2 -> s4[0]
        (3.8, 0.0, 0.0),     # res 3 -> s4[1]
        (7.6, 0.0, 0.0),     # res 4 -> s4[2]
        (11.4, 0.0, 0.0),    # res 5 -> s4[3]
        (30.0, 0.0, 0.0),    # res 6 (neck)
        (33.8, 0.0, 0.0),    # res 7 (neck)
        (37.6, 0.0, 0.0),    # res 8 (neck)
    ]
    _write_synthetic_cif(
        cif,
        target_coords=t_pts,
        binder_seq="ADEFGH",
        binder_shift=(0.5, -5.0, 0.0),  # collides with arm2 CTLD A1..3 at y=-5.0!
        glycan_coords=[("C", "C1", "C", (3.8, 3.0, 0.0)), ("D", "O4", "O", (4.0, 4.0, 0.0))],
    )
    pdb = tmp_path / "glyco_s4.pdb"
    structure.cif_to_pdb(cif, pdb)
    pdb_lines = pdb.read_text(encoding="utf-8").splitlines()
    het_lines = [ln for ln in pdb_lines if ln.startswith("HETATM")]
    atom_lines = [ln for ln in pdb_lines if ln.startswith("ATOM  ")]
    assert len(het_lines) == 2
    assert all(" NAG " in ln for ln in het_lines)
    assert len(atom_lines) > 0 and all(ln[21] in ("A", "B") for ln in atom_lines)

    ref_cif = tmp_path / "arm2_ref.cif"
    _write_arm2_ref_cif(ref_cif)
    ctld_ref = structure.load_ctld_clash_ref(ref_cif, s4_range=(4, 7))
    cx = structure.load_structure(cif)

    # Without pred_s4_range, 8-res target tries s4_range (4..7) which is misaligned/shifted and misses clash;
    # WITH pred_s4_range=[2, 5], exact 4 Sushi4 CAs align cleanly and detect the CTLD clash!
    c_aligned = structure.compute_ctld_clashes(cx, ctld_ref, pred_s4_range=[2, 5])
    assert c_aligned["ctld_hv25"] > 0 and c_aligned["ctld_ca38"] > 0 and c_aligned["intact_clash_ok"] == 0

    clean_cif = tmp_path / "glyco_s4_clean.cif"
    _write_synthetic_cif(clean_cif, target_coords=t_pts, binder_seq="ADEFGH", binder_shift=(0.5, 6.0, 0.0))
    c_clean = structure.compute_ctld_clashes(structure.load_structure(clean_cif), ctld_ref, pred_s4_range=[2, 5])
    assert c_clean["ctld_hv25"] == 0 and c_clean["intact_clash_ok"] == 1


def test_pure_numpy_metrics_and_opt_in_objective_J(tmp_path: Path) -> None:
    # Ensure af3_hall imports no torch/biotite/gemmi at module import or runtime scoring
    for forbidden_mod in ("biotite", "gemmi"):
        assert forbidden_mod not in sys.modules

    stereo_cif = tmp_path / "stereo.cif"
    _write_full_stereo_glyco_cif(stereo_cif, include_trp_ch_pi=True)
    cx = structure.load_structure(stereo_cif)
    assert structure.compute_glyco_stereo_ok(cx, anchor_res_1based=2, expected_n_sugars=4) == 1
    assert structure.count_nonstem_sugars_hit(cx, cutoff=4.5, anchor_res_1based=2) >= 2
    assert structure.count_ch_pi_contacts(cx, dist_cutoff=5.0, tilt_deg=35.0) == 1
    assert structure.count_sushi4_contacts(cx, cutoff=4.5) >= 1

    # Mock/minimal CIF (missing CG/ND2 and pyranose ring atoms) safely returns 0 without raising
    mock_cif = tmp_path / "mock.cif"
    _write_synthetic_cif(mock_cif, binder_seq="WEEFGHIK", glycan_coords=[("C", "C1", "C", (3.8, 2.0, 0.0))])
    cx_mock = structure.load_structure(mock_cif)
    assert structure.compute_glyco_stereo_ok(cx_mock, anchor_res_1based=2, expected_n_sugars=1) == 0

    # Bare complex (no glycan) returns glyco_stereo_ok == 1
    bare_cif = tmp_path / "bare.cif"
    _write_synthetic_cif(bare_cif, binder_seq="ADEFGHIK", glycan_coords=None)
    assert structure.compute_glyco_stereo_ok(structure.load_structure(bare_cif), expected_n_sugars=0) == 1

    # Opt-in compute_objective_J weights: default 0.0 preserves legacy J identically
    legacy_cfg = load_config(None, [])
    j_legacy = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 3, 0.4, legacy_cfg)
    j_legacy_with_extras = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 3, 0.4, legacy_cfg,
        glycan_contacts_45=20, nonstem_sugars_hit=3, ch_pi_contacts=2,
        binder_plddt=0.9, glyco_stereo_ok=0, rg_ratio=1.3, sushi4_contacts=20, n_forbidden_aa=3,
    )
    assert j_legacy_with_extras == pytest.approx(j_legacy, abs=1e-12)

    weighted_cfg = load_config(
        None,
        [
            "w_glycan_contacts=0.25",
            "w_nonstem_sugars=0.20",
            "w_ch_pi=0.10",
            "w_binder_plddt=0.15",
            "w_stereo_penalty=0.50",
            "w_rg_penalty=0.50",
            "w_excess_sushi4=0.03",
            "sushi4_max_contacts=14",
            "w_forbidden_aa=2.0",
        ],
    )
    j_weighted = scoring.compute_objective_J(
        0.5, 0.7, 0.2, 0.1, 3, 0.4, weighted_cfg,
        glycan_contacts_45=20, nonstem_sugars_hit=3, ch_pi_contacts=2,
        binder_plddt=0.8, glyco_stereo_ok=0, rg_ratio=1.2, sushi4_contacts=19, n_forbidden_aa=1,
    )
    expected_delta = (
        0.25 * 1.0
        + 0.20 * 1.0
        + 0.10 * 2.0
        + 0.15 * 0.8
        - 0.50 * 1.0
        - 0.50 * 0.2
        - 0.03 * 5.0
        - 2.0 * 1.0
    )
    assert j_weighted == pytest.approx(j_legacy + expected_delta, abs=1e-9)


def test_carb_blosum_and_ligand_mpnn_biased_proposals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert proposals.forbidden_positions("ACNATSCP") == [1, 2, 4, 6, 7]

    # 1) carb_blosum respects exclude_aa="CP", forbid_sequon=True, and wf_cap_frac
    rng = np.random.default_rng(123)
    high_wf_seq = "WWFFWWFFADEFGHIK"  # 8/16 = 0.50 >= 0.12
    for _ in range(40):
        prop = proposals.propose_mutant(
            rng, high_wf_seq, [8, 9, 10, 11], n_mut=2, method="carb_blosum", wf_cap_frac=0.12
        )
        for idx in prop["positions"]:
            assert prop["seq"][idx] not in ("W", "F", "C", "P")
        assert proposals.cp_count(prop["seq"]) == 0
        assert proposals.sequon_count(prop["seq"]) == 0

    # 2) allow_cur_forbidden=True purges C/P/sequons first without introducing new violations
    dirty = "ACPFANAT"  # violations at 1(C), 2(P), 4(N), 6(T)
    cur = dirty
    for s_idx in range(6):
        prop = proposals.propose_mutant(
            rng, cur, [0, 3], n_mut=1, method="carb_blosum", allow_cur_forbidden=True, step=s_idx
        )
        prev_v = proposals.forbidden_positions(cur)
        next_v = proposals.forbidden_positions(prop["seq"])
        if prev_v:
            assert len(next_v) < len(prev_v)
            assert prop["positions"][0] in prev_v
        cur = prop["seq"]
    assert proposals.cp_count(cur) == 0 and proposals.sequon_count(cur) == 0

    # 3) ligand_mpnn_biased falls back cleanly to carb_blosum offline when assets are missing
    offline_sampler = proposals.LigandMPNNBiasedSampler(
        mpnn_dir=tmp_path / "missing_mpnn",
        checkpoint=tmp_path / "missing.pt",
        mpnn_python=tmp_path / "missing_py",
        tmp_dir=tmp_path,
    )
    prop_off = proposals.propose_mutant(
        rng, "ADEFGHIK", [0, 1], n_mut=1, method="ligand_mpnn_biased", mpnn=offline_sampler
    )
    assert prop_off["method"] == "carb_blosum"
    assert proposals.cp_count(prop_off["seq"]) == 0 and proposals.sequon_count(prop_off["seq"]) == 0

    # 4) Subprocess LigandMPNNBiasedSampler preserves sugar HETATM, zeros C/P/sequons, and caches 5 steps
    fake_dir = tmp_path / "LigandMPNN"
    fake_dir.mkdir()
    (fake_dir / "run.py").write_text("# mock\n", encoding="utf-8")
    fake_ckpt = tmp_path / "ligandmpnn.pt"
    fake_ckpt.write_text("ckpt", encoding="utf-8")
    cif_path = tmp_path / "holo.cif"
    _write_synthetic_cif(
        cif_path,
        binder_seq="ADEFGHIK",
        glycan_coords=[("C", "C1", "C", (3.8, 3.0, 0.0))],
    )

    sub_calls: list[tuple[list[str], bool]] = []

    def _fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        pdb_p = Path(cmd[4])
        out_d = Path(cmd[5])
        pdb_txt = pdb_p.read_text(encoding="utf-8")
        has_hetatm = any(ln.startswith("HETATM") and " NAG " in ln for ln in pdb_txt.splitlines())
        sub_calls.append((list(cmd), has_hetatm))
        # Logits strongly favoring C, P, N (sequon trap at pos 0 if seq[2]=='T') and Q
        lp = np.full((8, 21), -20.0, dtype=np.float64)
        lp[:, proposals.MPNN_ALPHABET.index("C")] = 10.0
        lp[:, proposals.MPNN_ALPHABET.index("P")] = 10.0
        lp[:, proposals.MPNN_ALPHABET.index("Q")] = 5.0
        np.savez(out_d / "logits.npz", log_probs=lp, chain_mask=np.ones(8, dtype=bool))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(proposals.subprocess, "run", _fake_subprocess_run)
    sampler = proposals.LigandMPNNBiasedSampler(
        mpnn_dir=fake_dir,
        checkpoint=fake_ckpt,
        mpnn_python=sys.executable,
        refresh_interval=5,
        tmp_dir=tmp_path,
    )
    # Steps 0..4 reuse cache (1 subprocess call); step 5 refreshes (2nd subprocess call)
    for st in range(6):
        aa, m_used = sampler.sample_position(
            rng, list("ADEFGHIK"), 0, struct_path=cif_path, step=st, seed=st
        )
        assert m_used == "ligand_mpnn_biased"
        assert aa == "Q"  # C and P strictly zeroed despite higher raw MPNN logit!
    assert len(sub_calls) == 2
    assert all(has_het for _, has_het in sub_calls)


def test_mcmc_lazy_bare_mask_refresh_clean_export_and_shared_runner(tmp_path: Path) -> None:
    import csv

    target_seq = "ANAA"

    # 1) Lazy -bare (K=5): step 0 (2 calls), step 1 worse (1 call), step 2 glyco improves (2 calls),
    # step 3 worse (1 call), step 4 worse (1 call), step 5 (5%5==0 -> 2 calls), step 6 worse (1 call)
    lazy_dir = tmp_path / "lazy_run"
    cfg_lazy = load_config(
        None,
        [
            f"out_dir={lazy_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            f"target_seq={target_seq}",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=6",
            "losses=glyco_delta",
            "lazy_bare_interval=5",
            "seed=3",
            "T_init=0.001",
        ],
    )
    cfg_lazy["force_proposals"] = {
        1: ["ADDFGHIK"],  # no bonus -> no +glyco improvement
        2: ["WEEFGHIK"],  # +glyco improves -> triggers bare eval!
        3: ["ADDFGHIK"],
        4: ["ADDFGHIK"],
        5: ["ADDFGHIK"],  # step % 5 == 0 -> triggers bare eval!
        6: ["ADDFGHIK"],
    }
    lazy_runner = MockAF3Runner(target_len=len(target_seq))
    mcmc.run(cfg_lazy, runner=lazy_runner)
    assert len(lazy_runner.calls) == 10  # 2 + 1 + 2 + 1 + 1 + 2 + 1 = 10 (vs 14 without lazy bare!)
    lazy_rows = [json.loads(ln) for ln in (lazy_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["bare_evaluated"] for r in lazy_rows] == [True, False, True, False, False, True, False]

    # 2) Dynamic mask refresh + allow_init_forbidden=True + best_clean_glyco.cif + clean export
    class _DynamicMaskRunner(MockAF3Runner):
        def predict_json(self, payload: dict[str, Any], out_dir: Path, job_name: str):
            cif_p, summary, conf = super().predict_json(payload, out_dir, job_name)
            prot_entries = [e["protein"] for e in payload["sequences"] if "protein" in e]
            b_seq = prot_entries[-1]["sequence"]
            # Move residue 3 (index 2) close to target when 'Q' is at index 0
            if b_seq[0] == "Q" and len(prot_entries) > 1:
                lines = cif_p.read_text(encoding="utf-8").splitlines()
                new_lines: list[str] = []
                for ln in lines:
                    if " B 3 " in ln:
                        toks = ln.split()
                        toks[7] = "4.000"
                        toks[8] = "1.000"
                        toks[9] = "0.000"
                        ln = " ".join(toks)
                    new_lines.append(ln)
                cif_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            return cif_p, summary, conf

    clean_dir = tmp_path / "clean_evolve"
    cfg_clean = load_config(
        None,
        [
            f"out_dir={clean_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            f"target_seq={target_seq}",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=CPENATIK",  # dirty start: C, P, NAT sequon
            "steps=6",
            "losses=glyco_delta",
            "mutation_method=carb_blosum",
            "mutation_rate=2-1",
            "allow_init_forbidden=True",
            "w_forbidden_aa=2.0",
            "mask_refresh_interval=2",
            "p_nonint=0.15",
            "seed=11",
            "T_init=0.01",
        ],
    )
    shared_runner = _DynamicMaskRunner(target_len=len(target_seq))
    mcmc.run(cfg_clean, runner=shared_runner)
    assert (clean_dir / "best_clean_glyco.cif").exists()
    assert (clean_dir / "best_clean_summary.json").exists()
    bs = json.loads((clean_dir / "best_summary.json").read_text(encoding="utf-8"))
    assert bs["best_clean_sequence"] is not None
    assert proposals.cp_count(bs["best_clean_sequence"]) == 0
    assert proposals.sequon_count(bs["best_clean_sequence"]) == 0

    mc2_path = clean_dir / "mc2_candidates.tsv"
    with mc2_path.open(encoding="utf-8") as fh:
        mc2_rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(mc2_rows) >= 1
    for r in mc2_rows:
        assert r["cys_cnt"] == "0" and r["pro_cnt"] == "0" and r["sequon_cnt"] == "0"
        assert proposals.cp_count(r["sequence"]) == 0 and proposals.sequon_count(r["sequence"]) == 0

    # Verify shared runner reuse across a second independent mcmc.run call
    n_calls_before = len(shared_runner.calls)
    cfg_arm2 = load_config(
        None,
        [
            f"out_dir={tmp_path / 'shared_arm2'}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            f"target_seq={target_seq}",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=QDEFGHIK",
            "steps=2",
            "losses=glyco_delta",
            "mask_refresh_interval=2",
            "seed=12",
        ],
    )
    mcmc.run(cfg_arm2, runner=shared_runner)
    assert len(shared_runner.calls) > n_calls_before
    st_arm2 = json.loads((tmp_path / "shared_arm2" / "state.json").read_text(encoding="utf-8"))
    assert 2 in st_arm2["mutable_masks"]["B"]  # refreshed mask picked up res 3 (0-based 2)!


def test_npst_purge_convergence_and_ligand_mpnn_source_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) N-P-[ST] motifs under allow_cur_forbidden=True never raise, never increase total violations, and purge cleanly
    for motif_seq in ("ANPTGGGG", "ANPSGGGG", "ADEANPTK", "ANPTS", "NNPTS"):
        cur = motif_seq
        rng = np.random.default_rng(7)
        for _ in range(15):
            v_before = proposals.cp_count(cur) + proposals.sequon_count(cur)
            if v_before == 0:
                break
            prop = proposals.propose_mutant(
                rng, cur, [0, 4, 5], n_mut=1, method="carb_blosum", allow_cur_forbidden=True
            )
            cur = prop["seq"]
            v_after = proposals.cp_count(cur) + proposals.sequon_count(cur)
            assert v_after <= v_before
        assert proposals.cp_count(cur) == 0 and proposals.sequon_count(cur) == 0
        # Clean sequence stays clean even with allow_cur_forbidden=True
        prop_clean = proposals.propose_mutant(
            rng, cur, [0, 4, 5], n_mut=1, method="carb_blosum", allow_cur_forbidden=True
        )
        assert proposals.cp_count(prop_clean["seq"]) == 0
        assert proposals.sequon_count(prop_clean["seq"]) == 0

    # 2) 200 random 20-aa seeds (with forced N-P-[ST] coverage) converge 200/200 to 0 C/P/sequon
    fuzz_rng = np.random.default_rng(2026)
    for trial in range(200):
        arr = fuzz_rng.choice(list(proposals.CANONICAL_AAS), size=20)
        if trial < 40:
            p_idx = int(fuzz_rng.integers(0, 17))
            arr[p_idx : p_idx + 3] = ["N", "P", "T" if trial % 2 == 0 else "S"]
        cur = "".join(arr)
        for _ in range(30):
            v0 = proposals.cp_count(cur) + proposals.sequon_count(cur)
            if v0 == 0:
                break
            prop = proposals.propose_mutant(
                fuzz_rng, cur, [0, 1, 2, 10], n_mut=2, method="carb_blosum", allow_cur_forbidden=True
            )
            cur = prop["seq"]
            assert proposals.cp_count(cur) + proposals.sequon_count(cur) <= v0
        assert proposals.cp_count(cur) == 0 and proposals.sequon_count(cur) == 0

    # 3) Full mcmc.run on ADEANPTK completes cleanly without ForbiddenSequenceError
    ade_dir = tmp_path / "adeanptk_run"
    cfg_ade = load_config(
        None,
        [
            f"out_dir={ade_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEANPTK",
            "steps=8",
            "losses=glyco_delta",
            "mutation_method=carb_blosum",
            "mutation_rate=1-1",
            "allow_init_forbidden=True",
            "w_forbidden_aa=2.0",
            "seed=5",
            "T_init=1.0",
        ],
    )
    mcmc.run(cfg_ade, runner=MockAF3Runner(target_len=4))
    ade_bs = json.loads((ade_dir / "best_summary.json").read_text(encoding="utf-8"))
    assert ade_bs["best_clean_sequence"] is not None
    assert proposals.cp_count(ade_bs["best_clean_sequence"]) == 0
    assert proposals.sequon_count(ade_bs["best_clean_sequence"]) == 0

    # 4) LigandMPNNBiasedSampler: empty seq_chars guard, cwd=mpnn_dir, and last_source observability
    sampler_off = proposals.LigandMPNNBiasedSampler(
        mpnn_dir=tmp_path / "no_mpnn",
        checkpoint=tmp_path / "no.pt",
        mpnn_python=tmp_path / "no_py",
        tmp_dir=tmp_path,
    )
    with pytest.raises(ValueError):
        sampler_off.sample_position(np.random.default_rng(0), [], 0, struct_path=None)

    aa_fb, m_fb = sampler_off.sample_position(
        np.random.default_rng(0), list("ADEFGHIK"), 0, struct_path=None
    )
    assert m_fb == "carb_blosum" and aa_fb not in ("C", "P")
    assert sampler_off.last_source == "carb_blosum_fallback"

    fake_dir = tmp_path / "LigandMPNN_cwd"
    fake_dir.mkdir()
    (fake_dir / "run.py").write_text("# mock\n", encoding="utf-8")
    fake_ckpt = tmp_path / "lmpnn_cwd.pt"
    fake_ckpt.write_text("ckpt", encoding="utf-8")
    cif_path = tmp_path / "holo_cwd.cif"
    _write_synthetic_cif(
        cif_path, binder_seq="ADEFGHIK", glycan_coords=[("C", "C1", "C", (3.8, 3.0, 0.0))]
    )
    observed_cwds: list[str | None] = []

    def _fake_run_cwd(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        observed_cwds.append(kwargs.get("cwd"))
        out_d = Path(cmd[5])
        lp = np.full((8, 21), -20.0, dtype=np.float64)
        lp[:, proposals.MPNN_ALPHABET.index("Q")] = 5.0
        np.savez(out_d / "logits.npz", log_probs=lp, chain_mask=np.ones(8, dtype=bool))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(proposals.subprocess, "run", _fake_run_cwd)
    sampler_on = proposals.LigandMPNNBiasedSampler(
        mpnn_dir=fake_dir,
        checkpoint=fake_ckpt,
        mpnn_python=sys.executable,
        tmp_dir=tmp_path,
    )
    lmpnn_dir = tmp_path / "lmpnn_obs_run"
    cfg_lmpnn = load_config(
        None,
        [
            f"out_dir={lmpnn_dir}",
            f"log_dir={lmpnn_dir}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=2",
            "losses=glyco_delta",
            "mutation_method=ligand_mpnn_biased",
            "seed=9",
        ],
    )
    mcmc.run(cfg_lmpnn, mpnn=sampler_on, runner=MockAF3Runner(target_len=4))
    assert observed_cwds and all(c == str(fake_dir) for c in observed_cwds)
    assert sampler_on.last_source == "ligand_mpnn_biased"
    rows = [json.loads(ln) for ln in (lmpnn_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["mpnn_source"] == "ligand_mpnn_biased" for r in rows[1:])
    assert "src=ligand_mpnn_biased" in (lmpnn_dir / "af3_hall_af3_hall_run.log").read_text(encoding="utf-8")


def test_best_clean_bare_cif_created_under_lazy_bare_interval(tmp_path: Path) -> None:
    # Step 0 starts dirty (WEEFGHKC -> has C, high +glyco bonus).
    # Step 1 rejects; Step 2 transitions to clean ADEFGHIK (lower J, accepted via T_init=10.0)
    # on a non-lazy-bare-interval step under lazy_bare_interval=5.
    # Regression check: initializing best_clean_* MUST trigger -bare so best_clean_bare.cif exists!
    run_dir = tmp_path / "dirty_then_clean_lazy"
    cfg = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=ANAA",
            "target_n_pos=2",
            "glycoform=A1G0F",
            "binder_seq=WEEFGHKC",
            "steps=3",
            "losses=glyco_delta",
            "lazy_bare_interval=5",
            "allow_init_forbidden=True",
            "T_init=10.0",
            "seed=4",
        ],
    )
    cfg["force_proposals"] = {
        1: ["WEEFGHIC"],  # stays dirty at step 1
        2: ["ADEFGHIK"],  # clean, lower J -> accepted via Metropolis at T_init=10.0
        3: ["ADDFGHIK"],
    }
    mcmc.run(cfg, runner=MockAF3Runner(target_len=4))

    assert (run_dir / "best_clean_glyco.cif").exists()
    assert (run_dir / "best_clean_bare.cif").exists()
    bs = json.loads((run_dir / "best_summary.json").read_text(encoding="utf-8"))
    bcs = json.loads((run_dir / "best_clean_summary.json").read_text(encoding="utf-8"))
    assert bs["best_clean_sequence"] == "ADEFGHIK"
    assert set(bs["best_clean_cifs"]) == {"glyco", "bare"}
    assert set(bcs["best_cifs"]) == {"glyco", "bare"}
    for p in bs["best_clean_cifs"].values():
        assert Path(p).exists()
    for p in bcs["best_cifs"].values():
        assert Path(p).exists()
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[2]["bare_evaluated"] is True


def test_scoped_sushi4_alignment_and_arm2_ctld_repulsion(tmp_path: Path) -> None:
    """Verify scoped `align_res_range`, `sushi4_res_range`, `arm2_ctld_contacts`, and `w_arm2_ctld` penalties."""
    from af3_hall.config import DEFAULTS

    # 1) Backward-compatible defaults
    assert DEFAULTS["align_res_range"] is None
    assert DEFAULTS["sushi4_res_range"] is None
    assert DEFAULTS["ctld_res_range"] is None
    assert DEFAULTS["w_arm2_ctld"] == 0.0
    assert DEFAULTS["w_arm2_ctld_trigger"] == 0.0
    assert DEFAULTS["save_accepted_cifs"] is False

    # 2) Build two 10-residue target complexes:
    #    - residues 1..4 = CTLD domain (hinge-rotated/shifted in `pred` vs `ref`)
    #    - residues 5..10 = Sushi4 domain (identical rigid frame in `pred` and `ref`)
    #    - binder B placed near Sushi4 (5..10) in both -> scoped Sushi4 RMSD == 0.0, full-chain RMSD > 3.0!
    ref_target = [
        (-20.0, 10.0, 0.0), (-16.2, 10.0, 0.0), (-12.4, 10.0, 0.0), (-8.6, 10.0, 0.0),
        (0.0, 0.0, 0.0), (3.8, 0.0, 0.0), (7.6, 1.5, 0.0), (11.4, 0.0, 0.0), (15.2, 1.5, 0.0), (19.0, 0.0, 0.0),
    ]
    hinged_target = [
        (-20.0, -30.0, 15.0), (-16.2, -30.0, 15.0), (-12.4, -30.0, 15.0), (-8.6, -30.0, 15.0),
        (0.0, 0.0, 0.0), (3.8, 0.0, 0.0), (7.6, 1.5, 0.0), (11.4, 0.0, 0.0), (15.2, 1.5, 0.0), (19.0, 0.0, 0.0),
    ]
    ref_cif = tmp_path / "ref_hinge.cif"
    pred_s4_cif = tmp_path / "pred_s4.cif"
    pred_ctld_cif = tmp_path / "pred_ctld.cif"
    _write_synthetic_cif(ref_cif, target_coords=ref_target, binder_seq="ADEFGH", binder_shift=(3.8, 3.0, 0.0))
    _write_synthetic_cif(pred_s4_cif, target_coords=hinged_target, binder_seq="ADEFGH", binder_shift=(3.8, 3.0, 0.0))
    _write_synthetic_cif(pred_ctld_cif, target_coords=hinged_target, binder_seq="ADEFGH", binder_shift=(-18.0, -30.0, 15.0))

    ref_cx = structure.load_structure(ref_cif)
    s4_cx = structure.load_structure(pred_s4_cif)
    ctld_cx = structure.load_structure(pred_ctld_cif)

    rmsd_unscoped = structure.compute_core_ca_rmsd(s4_cx, ref_cx, align_res_range=None)
    rmsd_scoped = structure.compute_core_ca_rmsd(s4_cx, ref_cx, align_res_range=(5, 10))
    assert rmsd_unscoped > 3.0
    assert rmsd_scoped == pytest.approx(0.0, abs=1e-6)

    # 3) Scoped Sushi4 contacts vs AF3-native CTLD contacts
    assert structure.count_sushi4_contacts(s4_cx, cutoff=4.5, res_range=(5, 10)) >= 1
    assert structure.count_arm2_ctld_contacts(s4_cx, ctld_res_range=(1, 4), cutoff=4.5) == 0

    assert structure.count_sushi4_contacts(ctld_cx, cutoff=4.5, res_range=(5, 10)) == 0
    assert structure.count_sushi4_contacts(ctld_cx, cutoff=4.5, res_range=None) >= 1
    assert structure.count_arm2_ctld_contacts(ctld_cx, ctld_res_range=(1, 4), cutoff=4.5) > 0

    # 4) compute_objective_J penalty math & zero default backward compatibility
    cfg_def = load_config(None, [])
    j_base = scoring.compute_objective_J(0.4, 0.6, 0.2, 0.1, 2, 0.5, cfg_def, arm2_ctld_contacts=0)
    j_def_ctld = scoring.compute_objective_J(0.4, 0.6, 0.2, 0.1, 2, 0.5, cfg_def, arm2_ctld_contacts=10)
    assert j_def_ctld == pytest.approx(j_base, abs=1e-12)

    cfg_pen = load_config(None, ["w_arm2_ctld=0.05", "w_arm2_ctld_trigger=0.25"])
    j_clean = scoring.compute_objective_J(0.4, 0.6, 0.2, 0.1, 2, 0.5, cfg_pen, arm2_ctld_contacts=0)
    j_hit = scoring.compute_objective_J(0.4, 0.6, 0.2, 0.1, 2, 0.5, cfg_pen, arm2_ctld_contacts=10)
    assert j_clean == pytest.approx(j_base, abs=1e-12)
    assert j_hit == pytest.approx(j_base - (0.25 + 0.05 * 10), abs=1e-12)

    # 5) End-to-end mcmc.run exposes arm2_ctld_contacts, bare_evaluated, and save_accepted_cifs
    run_dir = tmp_path / "arm2_ctld_mcmc"
    cfg_run = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=AAAAANAAAA",
            "target_n_pos=6",
            "glycoform=A1G0F",
            "binder_seq=ADEFGHIK",
            "steps=3",
            "losses=glyco_delta",
            "align_res_range=[5, 10]",
            "sushi4_res_range=[5, 10]",
            "ctld_res_range=[1, 4]",
            "w_arm2_ctld=0.05",
            "w_arm2_ctld_trigger=0.25",
            "save_accepted_cifs=True",
            "T_init=1.0",
            "seed=7",
        ],
    )
    mcmc.run(cfg_run, runner=MockAF3Runner(target_len=10))
    step_rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all("arm2_ctld_contacts" in r and "bare_evaluated" in r for r in step_rows)
    assert "glyco_cif" in step_rows[0] and Path(step_rows[0]["glyco_cif"]).exists()
    bcs = json.loads((run_dir / "best_clean_summary.json").read_text(encoding="utf-8"))
    assert "arm2_ctld_contacts" in bcs and "bare_evaluated" in bcs
    assert bcs["bare_evaluated"] is True


def test_wave8_3state_decoy_n523_config_msa_and_hinge_penalty(tmp_path: Path) -> None:
    """Verify 3-state [glyco, bare, decoy_n523] config, MSA cropping, and hinge penalty."""
    from af3_hall.config import DEFAULTS
    from af3_hall.predictor import build_state_af3_json

    assert DEFAULTS["decoy_n523_seq"] is None
    assert DEFAULTS["decoy_n523_n_pos"] == 51
    assert DEFAULTS["decoy_n523_glycoform"] is None
    assert DEFAULTS["w_decoy_n523"] == 0.0
    assert DEFAULTS["decoy_n523_floor"] == 0.20
    assert DEFAULTS["mask_states"] is None

    full_seq = "MQWERTYIPSDFGHKLNVACAAAAANSTTTT"
    decoy_seq = full_seq[2:12]  # 10 aa substring
    target_seq = full_seq[12:]  # 19 aa substring
    msa_path = tmp_path / "msa_full.json"
    msa_path.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": full_seq,
                            "unpairedMsa": f">q\n{full_seq}\n>h1\n{'A' * len(full_seq)}\n",
                            "pairedMsa": "",
                            "templates": [],
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(
        None,
        [
            f"target_seq={target_seq}",
            "target_n_pos=14",
            "glycoform=A3G3F",
            f"target_msa_json={msa_path}",
            f"decoy_n523_seq={decoy_seq}",
            "decoy_n523_n_pos=5",
        ],
    )
    states = build_states_from_config(cfg)
    assert [s["name"] for s in states] == ["glyco", "bare", "decoy_n523"]
    assert states[1]["lazy"] is True and states[1]["weight"] == -1.0
    assert states[2]["lazy"] is True and states[2]["weight"] == -1.0
    assert states[2]["chains"][2]["glycoform"] == "A3G3F"
    assert states[2]["chains"][2]["anchor_res_1based"] == 5

    af3_decoy = build_state_af3_json("decoy_test", states[2], {"B": "ADEFGHIK"})
    prot_a = af3_decoy["sequences"][0]["protein"]
    assert prot_a["sequence"] == decoy_seq
    msa_lines = prot_a["unpairedMsa"].splitlines()
    assert msa_lines[1] == decoy_seq
    assert len(msa_lines[3]) == len(decoy_seq)
    ligs = [s["ligand"] for s in af3_decoy["sequences"] if "ligand" in s]
    assert len(ligs) == 12  # A3G3F has 12 sugar nodes

    # Hinge penalty: 0.0 when w_decoy_n523=0 or iptm <= 0.20, -2.5*(x-0.20) above floor
    cfg_zero = load_config(None, [])
    j_base = scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 2, 0.4, cfg_zero, iptm_decoy_n523=0.0)
    assert scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 2, 0.4, cfg_zero, iptm_decoy_n523=0.8) == pytest.approx(j_base, abs=1e-12)

    cfg_pen = load_config(None, ["w_decoy_n523=2.5", "decoy_n523_floor=0.20"])
    assert scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 2, 0.4, cfg_pen, iptm_decoy_n523=0.10) == pytest.approx(j_base, abs=1e-12)
    assert scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 2, 0.4, cfg_pen, iptm_decoy_n523=0.20) == pytest.approx(j_base, abs=1e-12)
    assert scoring.compute_objective_J(0.5, 0.7, 0.2, 0.1, 2, 0.4, cfg_pen, iptm_decoy_n523=0.60) == pytest.approx(j_base - 1.0, abs=1e-12)


def test_extract_state_context_skips_arm2_ranges_on_101aa_decoy_n523(tmp_path: Path) -> None:
    """Verify extract_state_context skips arm2 ranges and ctld_ref on 101-aa decoy_n523."""
    from af3_hall.predictor import AF3Prediction

    arm2_cif = tmp_path / "arm2_ref.cif"
    decoy_cif = tmp_path / "decoy_101.cif"
    arm2_pts = [(i * 3.8, 0.0, 0.0) for i in range(215)]
    decoy_pts = [(i * 3.8, 0.0, 0.0) for i in range(101)]
    _write_synthetic_cif(arm2_cif, target_coords=arm2_pts, binder_seq="ADEFGHIK", binder_shift=(10.0, 2.0, 0.0))
    _write_synthetic_cif(decoy_cif, target_coords=decoy_pts, binder_seq="ADEFGHIK", binder_shift=(10.0, 2.0, 0.0))

    ref_cx = structure.load_structure(arm2_cif)
    dec_cx = structure.load_structure(decoy_cif)
    ctld_ref = structure.load_ctld_clash_ref(arm2_cif, s4_range=(139, 201))

    n_tok = 101 + 8
    pred_decoy = AF3Prediction(
        state_name="decoy_n523",
        cif_path=decoy_cif,
        summary={"chain_iptm": [0.45, 0.45], "iptm": 0.45, "ptm": 0.7, "ranking_score": 0.5},
        confidences={"atom_plddts": [80.0] * (len(dec_cx.target.xyz) + len(dec_cx.binder.xyz))},
        complex_coords=dec_cx,
        pae=np.full((n_tok, n_tok), 5.0),
        token_chain_ids=(["A"] * 101) + (["B"] * 8),
        token_coords=np.vstack([dec_cx.target.ca_coords(), dec_cx.binder.ca_coords()]),
        iptm_binder=0.45,
        wall_s=0.01,
    )
    decoy_spec = {
        "name": "decoy_n523",
        "weight": -1.0,
        "lazy": True,
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": "A" * 101},
            {"type": "protein", "id": "B", "mutable": True},
        ],
    }
    cfg = load_config(
        None,
        [
            "align_res_range=[139, 201]",
            "sushi4_res_range=[139, 201]",
            "ctld_res_range=[1, 138]",
            "w_arm2_ctld=0.05",
            "w_decoy_n523=2.5",
        ],
    )
    ctx = scoring.extract_state_context(decoy_spec, pred_decoy, ref_cx, [0, 1], cfg, ctld_ref=ctld_ref)
    assert ctx["sushi4_contacts"] == 0
    assert ctx["arm2_ctld_contacts"] == 0
    assert ctx["rmsd_core"] == 0.0
    assert ctx["ctld_hv25"] == 0
    assert ctx["ctld_ca38"] == 0
    assert ctx["intact_clash_ok"] == 1


def test_wave8_3state_lazy_negatives_and_mask_states_isolation(tmp_path: Path) -> None:
    """Verify lazy skipping/eval of bare+decoy_n523 and mask_states=['glyco'] isolation."""
    from af3_hall.config import build_glyco_delta_states

    # 1) mask_states isolation: bare touches pos 3 and decoy_n523 touches pos 5, while glyco touches only pos 0.
    cif_g = tmp_path / "mask_g.cif"
    cif_b = tmp_path / "mask_b.cif"
    cif_d = tmp_path / "mask_d.cif"
    t_pts = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (200.0, 0.0, 0.0), (300.0, 0.0, 0.0)]
    # Place binder pos 0 near target pos 0 (0,0,0), and binder residues stride +10A apart so only target contact hits
    _write_synthetic_cif(cif_g, target_coords=t_pts, binder_seq="ADEFGH", binder_shift=(0.0, 3.0, 0.0))
    _write_synthetic_cif(cif_b, target_coords=[(23.8, 23.0, 0.0)] * 4, binder_seq="ADEFGH", binder_shift=(0.0, 0.0, 0.0))
    _write_synthetic_cif(cif_d, target_coords=[(31.4, 23.0, 0.0)] * 4, binder_seq="ADEFGH", binder_shift=(0.0, 0.0, 0.0))

    coords_map = {
        "glyco": structure.load_structure(cif_g),
        "bare": structure.load_structure(cif_b),
        "decoy_n523": structure.load_structure(cif_d),
    }
    specs = build_glyco_delta_states("ANAA", 2, "A1G0F", decoy_n523_seq="ANAA", decoy_n523_anchor_res_1based=2)
    masks_union = mcmc._compute_mutable_masks_from_coords(
        {"mask_mode": "interface", "interface_dist": 6.0},
        specs,
        coords_map,
        {"B": "ADEFGH"},
        has_fixed_partner=True,
    )
    masks_glyco_only = mcmc._compute_mutable_masks_from_coords(
        {"mask_mode": "interface", "interface_dist": 6.0, "mask_states": ["glyco"]},
        specs,
        coords_map,
        {"B": "ADEFGH"},
        has_fixed_partner=True,
    )
    assert set(masks_union["B"]) > set(masks_glyco_only["B"])
    assert masks_glyco_only["B"] == [0, 1] or 3 not in masks_glyco_only["B"] and 5 not in masks_glyco_only["B"]

    # 2) 3-state lazy evaluation: skip bare + decoy_n523 on non-interval non-improving steps;
    #    trigger BOTH on interval steps, glyco improvements, and new best_clean acceptance.
    run_lazy = tmp_path / "wave8_lazy"
    cfg_lazy = load_config(
        None,
        [
            f"out_dir={run_lazy}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=AAAAANAAAA",
            "target_n_pos=6",
            "glycoform=A1G0F",
            "decoy_n523_seq=AANAA",
            "decoy_n523_n_pos=3",
            "w_decoy_n523=2.5",
            "binder_seq=VEEFGHIK",  # glyco bonus 0.10 (E at pos 1)
            "steps=4",
            "losses=glyco_delta",
            "lazy_bare_interval=4",
            "T_init=0.0001",
            "seed=3",
        ],
    )
    cfg_lazy["force_proposals"] = {
        1: ["TAAFGHIK"],  # non-improving -> skip bare & decoy_n523 (1 call)
        2: ["WEEFGHIK"],  # improves glyco (W at 0 + E at 1 = 0.25) -> eval bare & decoy_n523 (3 calls)
        3: ["TAAFGHIK"],  # non-improving -> skip bare & decoy_n523 (1 call)
        4: ["TAAFGHIK"],  # interval step 4 % 4 == 0 -> eval bare & decoy_n523 (3 calls)
    }
    runner_lazy = MockAF3Runner(target_len=10)
    mcmc.run(cfg_lazy, runner=runner_lazy)
    assert len(runner_lazy.calls) == 11  # 3 + 1 + 3 + 1 + 3
    lazy_rows = [json.loads(ln) for ln in (run_lazy / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["bare_evaluated"] for r in lazy_rows] == [True, False, True, False, True]
    assert [r["decoy_n523_evaluated"] for r in lazy_rows] == [True, False, True, False, True]

    # 3) Dirty -> first clean transition on non-interval non-improving step triggers BOTH bare & decoy_n523
    run_clean = tmp_path / "wave8_dirty_clean"
    cfg_clean = load_config(
        None,
        [
            f"out_dir={run_clean}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "target_seq=AAAAANAAAA",
            "target_n_pos=6",
            "glycoform=A1G0F",
            "decoy_n523_seq=AANAA",
            "decoy_n523_n_pos=3",
            "w_decoy_n523=2.5",
            "binder_seq=WEEFGHKC",
            "steps=2",
            "losses=glyco_delta",
            "lazy_bare_interval=5",
            "allow_init_forbidden=True",
            "T_init=10.0",
            "seed=4",
        ],
    )
    cfg_clean["force_proposals"] = {
        1: ["WEEFGHIC"],  # stays dirty
        2: ["ADEFGHIK"],  # first clean on non-interval non-improving step -> accepted & evals both neg states
    }
    mcmc.run(cfg_clean, runner=MockAF3Runner(target_len=10))
    assert (run_clean / "best_clean_glyco.cif").exists()
    assert (run_clean / "best_clean_bare.cif").exists()
    assert (run_clean / "best_clean_decoy_n523.cif").exists()
    clean_rows = [json.loads(ln) for ln in (run_clean / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert clean_rows[2]["bare_evaluated"] is True
    assert clean_rows[2]["decoy_n523_evaluated"] is True
    bcs = json.loads((run_clean / "best_clean_summary.json").read_text(encoding="utf-8"))
    assert bcs["decoy_n523_evaluated"] is True
    assert "iptm_decoy_n523" in bcs





# ---------------- --fastrelax (tmol FastRelax before scoring) ----------------
class _MockRelaxer:
    """Copies the AF3 CIF to <stem>_relaxed.cif and records calls (stands in for the tmol worker)."""

    def __init__(self, ok: bool = True) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.ok = ok

    def relax(self, in_cif: Any, out_cif: Any, *, focus_chains: Any = ()) -> dict[str, Any]:
        self.calls.append((Path(in_cif).name, tuple(focus_chains)))
        if not self.ok:
            return {"ok": False, "skipped": True, "error": "mock failure"}
        Path(out_cif).write_text(Path(in_cif).read_text(encoding="utf-8"), encoding="utf-8")
        return {"ok": True, "E_before": 10.0, "E_after": -5.0, "ca_rmsd": 0.3, "relax_sec": 0.01}

    def summary(self) -> str:
        return f"mock relaxer calls={len(self.calls)}"

    def close(self) -> None:
        pass


def test_fastrelax_cli_flags_config_defaults_and_predictor_hook(tmp_path: Path) -> None:
    import run_af3_glyco_evolve as cli

    a = cli.build_parser().parse_args(["--fastrelax", "--relax-scope", "shell", "--relax-repeats", "2"])
    assert a.fastrelax is True and a.relax_scope == "shell" and a.relax_repeats == 2
    assert cli.build_parser().parse_args([]).fastrelax is None  # off by default, config default stays False
    cfg0 = load_config(None, [])
    assert cfg0["fastrelax"] is False and cfg0["relax_scope"] == "all" and cfg0["relax_repeats"] == 1

    cfg = load_config(
        None,
        [f"out_dir={tmp_path / 'r'}", f"log_dir={tmp_path}", f"tmp_root={tmp_path}", "oligo=AB+", "binder_length=8,8",
         "losses=dual", "steps=2", "seed=1", "T_init=0.01"],
    )
    rx = _MockRelaxer()
    pred = predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=MockAF3Runner(target_len=4), relaxer=rx)
    out = pred.predict_all({"A": "ADEFGHIK", "B": "ADEFGHIK"}, seed=1, work_dir=tmp_path / "w", tag="t")
    assert rx.calls, "relaxer was never called"
    for p in out.values():
        assert p.relax is not None and p.relax["ok"] is True
        assert p.cif_path.name.endswith("_relaxed.cif") and p.cif_path.exists()
        assert p.cif_path.with_suffix(".relax.json").exists()
    # failed relax with on_fail=skip keeps the raw AF3 structure
    pred_skip = predictor.AF3Predictor(
        build_states_from_config(cfg), cfg, runner=MockAF3Runner(target_len=4), relaxer=_MockRelaxer(ok=False)
    )
    out2 = pred_skip.predict_all({"A": "ADEFGHIK", "B": "ADEFGHIK"}, seed=1, work_dir=tmp_path / "w2", tag="t")
    for p in out2.values():
        assert p.relax is not None and p.relax["ok"] is False and not p.cif_path.name.endswith("_relaxed.cif")
    # no relaxer unless fastrelax is on
    assert predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=MockAF3Runner(target_len=4)).relaxer is None


def test_fastrelax_mcmc_end_to_end_and_tmol_relaxer_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from af3_hall import relax as relax_mod

    run_dir = tmp_path / "rx_run"
    cfg = load_config(
        None,
        [f"out_dir={run_dir}", f"log_dir={tmp_path}", f"tmp_root={tmp_path}", "oligo=AB+", "binder_length=8,8",
         "losses=dual", "steps=2", "seed=3", "T_init=0.01"],
    )
    rx = _MockRelaxer()
    pred = predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=MockAF3Runner(target_len=4), relaxer=rx)
    mcmc.run(cfg, predictor=pred)
    assert len(rx.calls) >= 3  # step 0 + >=2 candidates
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2]

    # TmolRelaxer JSON-lines protocol against a fake worker (no torch/tmol needed): ok, error->raise, error->skip
    fake = tmp_path / "fake_worker.py"
    fake.write_text(
        "import sys, json, shutil\n"
        "for line in sys.stdin:\n"
        "    r = json.loads(line)\n"
        "    if r['in_cif'].endswith('bad.cif'):\n"
        "        print(json.dumps({'ok': False, 'error': 'boom'}), flush=True); continue\n"
        "    shutil.copy(r['in_cif'], r['out_cif'])\n"
        "    print(json.dumps({'ok': True, 'E_before': 1.0, 'E_after': 0.0, 'ca_rmsd': 0.1, 'relax_sec': 0.0, 'scope': r['scope'],\n"
        "                      'repeats': r['repeats'], 'focus': r['focus_chains']}), flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(relax_mod, "WORKER", fake)
    src = tmp_path / "x.cif"
    src.write_text("data_x\n", encoding="utf-8")
    bad = tmp_path / "bad.cif"
    bad.write_text("data_x\n", encoding="utf-8")
    rxr = relax_mod.TmolRelaxer(python=sys.executable, repeats=2, scope="shell", on_fail="raise", timeout_s=30)
    try:
        # the fake worker ignores the --device arg, so call it through python <fake> --device cuda:0
        meta = rxr.relax(src, tmp_path / "x_relaxed.cif", focus_chains=["B"])
        assert meta["ok"] and meta["scope"] == "shell" and meta["repeats"] == 2 and meta["focus"] == ["B"]
        assert (tmp_path / "x_relaxed.cif").exists()
        with pytest.raises(relax_mod.RelaxError):
            rxr.relax(bad, tmp_path / "bad_relaxed.cif")
        rxr.on_fail = "skip"
        m2 = rxr.relax(bad, tmp_path / "bad_relaxed.cif")
        assert m2["ok"] is False and m2["skipped"] is True
        assert "ok=1 fail=2" in rxr.summary()
    finally:
        rxr.close()
    with pytest.raises(ValueError):
        relax_mod.TmolRelaxer(scope="bogus")


def test_save_trajectory_modes_abpos(tmp_path: Path) -> None:
    def _run(mode: str | None) -> tuple[Path, list[dict[str, Any]]]:
        d = tmp_path / f"traj_{mode}"
        ov = [f"out_dir={d}", f"log_dir={tmp_path}", f"tmp_root={tmp_path}", "oligo=AB+", "binder_length=8,8",
              "losses=dual", "steps=6", "seed=5", "T_init=0.5"]
        if mode:
            ov.append(f"save_trajectory={mode}")
        cfg = load_config(None, ov)
        mcmc.run(cfg, predictor=predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=MockAF3Runner(target_len=4)))
        return d, [json.loads(ln) for ln in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines()]

    d_acc, rows = _run(None)  # default = accepted
    acc_steps = [r["step"] for r in rows if r["accepted"]]
    files = sorted(p.name for p in (d_acc / "trajectory").glob("*.cif"))
    assert files == [f"step_{k:04d}_acc_AB+.cif" for k in acc_steps] and acc_steps[0] == 0
    assert all("traj_cifs" in r for r in rows if r["accepted"]) and all("traj_cifs" not in r for r in rows if not r["accepted"])

    d_all, rows_all = _run("all")
    files_all = sorted(p.name for p in (d_all / "trajectory").glob("*.cif"))
    assert len(files_all) == len(rows_all) and any("_rej_" in f for f in files_all) == any(not r["accepted"] for r in rows_all)

    for bad in ("none", "bogus"):  # trajectory cannot be disabled
        with pytest.raises(ValueError):
            mcmc._save_trajectory_step({"save_trajectory": bad}, tmp_path, 1, True, {})


# ---------------- solubility loss + surface residues ----------------
class _Chain:
    def __init__(self, resnames, atom_res, elements, xyz):
        self.resnames, self.atom_res, self.elements, self.xyz = resnames, np.asarray(atom_res), elements, np.asarray(xyz, float)


def test_sasa_pi_composition_and_hinge_terms() -> None:
    from af3_hall import solubility as sol

    a = sol.atom_sasa(np.zeros((1, 3)), np.array([1.7]))[0]
    assert abs(a - 4 * np.pi * 3.1**2) / (4 * np.pi * 3.1**2) < 0.03
    two = sol.atom_sasa(np.array([[0, 0, 0], [30, 0, 0]], float), np.array([1.7, 1.7]))
    assert abs(two.sum() - 2 * a) < 1e-6
    shell = np.vstack([[0, 0, 0], 3.0 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
                                                  [.7, .7, 0], [-.7, -.7, 0], [.7, -.7, 0], [-.7, .7, 0], [0, .7, .7], [0, -.7, -.7],
                                                  [0, .7, -.7], [0, -.7, .7], [.7, 0, .7], [-.7, 0, -.7], [.7, 0, -.7], [-.7, 0, .7]])])
    assert sol.atom_sasa(shell, np.full(len(shell), 1.7))[0] < 0.05 * a  # enclosed atom is buried
    assert sol.isoelectric_point("K" * 10) > 10 and sol.isoelectric_point("E" * 10) < 4.7
    assert abs(sol.net_charge("ACDEFGHIKLMNQRSTVWY", sol.isoelectric_point("ACDEFGHIKLMNQRSTVWY"))) < 0.05
    gb1 = "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"
    ref = sol.load_reference()
    base = sol.composition_features("ACDEFGHIKLMNQRSTVWYACDEFGHIKLMNQRSTVWY")  # diverse composition: guards quiet
    mk = lambda hyd, chg, defi: {"hyd": hyd, "chg": chg, "pi_deficit": defi, "zdens": 0.03, **base}
    better = sol.solubility_loss_from_terms(sol.solubility_terms(mk(0.10, 0.60, 0.0), ref))   # beats natural on every driver
    natural = sol.solubility_loss_from_terms(sol.solubility_terms(mk(0.211, 0.416, 0.0), ref))  # natural medians
    worse = sol.solubility_loss_from_terms(sol.solubility_terms(mk(0.36, 0.25, 1.4), ref))
    assert better < 0.01 and 0.03 < natural < worse <= 2.0, (better, natural, worse)  # gradient exists below the natural median
    assert natural > 0.03  # natural proteins are NOT at 0: there is always something to improve
    bad = sol.solubility_terms({"hyd": 0.3, "chg": 0.4, "pi_deficit": 0.0, **sol.composition_features("A" * 40), "zdens": 0.03}, ref)
    assert bad["comp"] == sol.CAP and bad["lc"] == sol.CAP  # guards fire on degenerate sequences
    huge = sol.solubility_terms({**mk(0.10, 0.60, 0.0), "zdens": 0.45}, ref)
    assert huge["zd"] > 1.0  # absurd charge density is penalised
    assert sol._hinge(0.5, 0.4, 0.05) == pytest.approx(2.0) and sol._hinge(0.1, 0.4, 0.05) == 0.0 and sol._hinge(9, 0.4, 0.05) == sol.CAP
    assert sol._hinge(0.1, 0.4, 0.05, below=True) == sol.CAP
    assert sol.composition_features(gb1)["entropy"] > 3.5


def test_surface_indices_and_helper_cli(tmp_path: Path) -> None:
    from af3_hall import solubility as sol
    from af3_hall.config import AA3_TO_1
    import surface_residues as sr

    g = np.array([[x, y, z] for x in range(3) for y in range(3) for z in range(3)], float) * 3.8
    ch = _Chain(["GLY"] * 27, list(range(27)), ["C"] * 27, g)
    s = sol.surface_indices(ch, AA3_TO_1, 0.25)
    assert 13 not in s and 0 in s and 26 in s  # grid centre is buried, corners exposed
    pdb = tmp_path / "x.pdb"
    pdb.write_text("".join(f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {i*20.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n" for i in range(4)))
    r = sr.surface_residues(pdb)
    assert r["A"]["surface"] == [1, 2, 3, 4]
    r2 = sr.surface_residues(pdb, exclude="A:1,3-4")
    assert r2["A"]["surface"] == [2] and r2["A"]["excluded"] == [1, 3, 4]
    assert sr.surface_residues(pdb, exclude="2")["A"]["surface"] == [1, 3, 4]  # no chain prefix = all chains
    assert sr.main([str(pdb), "--exclude", "A:1", "--json"]) == 0


def test_mask_surface_exclude_and_solubility_loss_in_mcmc(tmp_path: Path) -> None:
    run_dir = tmp_path / "sol_run"
    cfg = load_config(
        None,
        [f"out_dir={run_dir}", f"log_dir={tmp_path}", f"tmp_root={tmp_path}", "oligo=AB+", "binder_length=8,8", "losses=dual,solubility",
         "loss_weights=1.0,0.3", "mask_mode=surface", "mask_exclude=[2,3]", "steps=6", "seed=2", "T_init=0.5"],
    )
    pred = predictor.AF3Predictor(build_states_from_config(cfg), cfg, runner=MockAF3Runner(target_len=4))
    mcmc.run(cfg, predictor=pred)
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    st = rows[0]["states"]["AB_pos"] if "AB_pos" in rows[0]["states"] else next(iter(rows[0]["states"].values()))
    assert "sol_loss" in st and 0.0 <= st["sol_loss"] <= 2.0 and {"sol_t_hyd", "sol_pi", "sol_max_frac"} <= set(st)
    import re
    for r in rows[1:]:
        for pos in re.findall(r"[A-Z](\d+)[A-Z]", r["mutations"]):
            assert int(pos) not in (2, 3), r["mutations"]  # excluded functional residues never mutate
    ex = mcmc._parse_mask_exclude({"A": "2-3", "B": [5]}, {"A": "AAAAAA", "B": "AAAAAA"})
    assert ex == {"A": {1, 2}, "B": {4}}
    with pytest.raises(ValueError):
        mcmc._parse_mask_exclude({"Z": [1]}, {"A": "AAA"})


def test_chain_pair_protein_and_glycan_iptm_losses_and_backward_compat(tmp_path: Path) -> None:
    """Verify chain-pair protein_iptm/glycan_iptm extraction on 14-chain AF3 matrices, losses, and 0-weight backward-compat."""
    from af3_hall.config import DEFAULTS

    assert DEFAULTS["w_glycan_iptm"] == 0.0
    assert DEFAULTS["w_ipsae_glycan"] == 0.0
    assert DEFAULTS["w_protein_iptm_pen"] == 0.0
    assert DEFAULTS["protein_iptm_floor"] == pytest.approx(0.15)
    assert "glycan_iptm" in mcmc._EXTRA_LOG_KEYS
    assert "protein_iptm" in mcmc._EXTRA_LOG_KEYS
    for lname in ("protein_iptm", "glycan_iptm", "ipsae_glycan_min"):
        assert lname in scoring.LOSS_REGISTRY

    # Build synthetic 14-chain CIF (A=4aa target, B=8aa binder, C..N=12 sugars)
    sugar_cids = [chr(ord("C") + k) for k in range(12)]
    gly_atoms = [(cid, "C1", "C", (4.0 + k * 0.5, 2.5, 0.0)) for k, cid in enumerate(sugar_cids)]
    cif_p = tmp_path / "cpx_14ch.cif"
    _write_synthetic_cif(cif_p, binder_seq="ADEFGHIK", glycan_coords=gly_atoms, include_target=True)
    cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B", glycan_chain_ids=sugar_cids)

    # 1) Standard AF3 order: [A, B, C..N] -> mut_idx=1, partner_idx=0, glycans=2..13
    tok_std = ["A"] * 4 + ["B"] * 8 + sugar_cids
    n_tok = len(tok_std)
    pae = np.full((n_tok, n_tok), 3.0, dtype=np.float64)
    np.fill_diagonal(pae, 0.5)
    cp_14 = [[0.0] * 14 for _ in range(14)]
    cp_14[1][0] = 0.72
    cp_14[0][1] = 0.72
    gly_scores = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.85]
    for j, gval in enumerate(gly_scores, start=2):
        cp_14[1][j] = gval
        cp_14[j][1] = gval
    summ_std = {
        "ptm": 0.82,
        "iptm": 0.22,
        "chain_iptm": [0.55, 0.31] + [0.40] * 12,
        "chain_pair_iptm": cp_14,
        "ranking_score": 0.75,
    }
    conf_std = {
        "pae": pae.tolist(),
        "token_chain_ids": tok_std,
        "atom_chain_ids": [c for c in sorted(cx.all_chains) for _ in range(len(cx.all_chains[c].xyz))],
        "atom_plddts": [88.0] * sum(len(cx.all_chains[c].xyz) for c in sorted(cx.all_chains)),
    }
    pred_std = predictor.AF3Prediction(
        state_name="glyco",
        cif_path=cif_p,
        summary=summ_std,
        confidences=conf_std,
        complex_coords=cx,
        pae=pae,
        token_chain_ids=tok_std,
        token_coords=None,
        iptm_binder=0.31,
    )
    state_spec = {
        "name": "glyco",
        "weight": 1.0,
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": "AAAA"},
            {"type": "protein", "id": "B", "mutable": True},
            {"type": "glycan", "anchor_chain": "A", "anchor_res_1based": 2, "glycoform": "A3G3F"},
        ],
    }
    cfg_default = load_config(None)
    ctx_std = scoring.extract_state_context(state_spec, pred_std, None, None, cfg_default)
    assert ctx_std["protein_iptm"] == pytest.approx(0.72, abs=1e-6)
    assert ctx_std["glycan_iptm"] == pytest.approx(0.85, abs=1e-6)
    assert ctx_std["glycan_iptm_mean"] == pytest.approx(sum(gly_scores) / 12.0, abs=1e-6)
    assert scoring.LOSS_REGISTRY["protein_iptm"](ctx_std) == pytest.approx(1.0 - 0.72, abs=1e-6)
    assert scoring.LOSS_REGISTRY["glycan_iptm"](ctx_std) == pytest.approx(1.0 - 0.85, abs=1e-6)
    assert scoring.LOSS_REGISTRY["ipsae_glycan_min"](ctx_std) == pytest.approx(1.0 - ctx_std["ipsae_glycan_min"], abs=1e-6)

    # 2) Reordered chains: [B, C..N, A] -> mut_idx=0, partner_idx=13, glycans=1..12
    tok_reord = ["B"] * 8 + sugar_cids + ["A"] * 4
    cp_reord = [[0.0] * 14 for _ in range(14)]
    cp_reord[0][13] = 0.64
    cp_reord[13][0] = 0.64
    for j, gval in enumerate(gly_scores, start=1):
        cp_reord[0][j] = gval
        cp_reord[j][0] = gval
    pred_reord = predictor.AF3Prediction(
        state_name="glyco",
        cif_path=cif_p,
        summary={**summ_std, "chain_pair_iptm": cp_reord},
        confidences={**conf_std, "token_chain_ids": tok_reord},
        complex_coords=cx,
        pae=pae,
        token_chain_ids=tok_reord,
        token_coords=None,
        iptm_binder=0.31,
    )
    ctx_reord = scoring.extract_state_context(state_spec, pred_reord, None, None, cfg_default)
    assert ctx_reord["protein_iptm"] == pytest.approx(0.64, abs=1e-6)
    assert ctx_reord["glycan_iptm"] == pytest.approx(0.85, abs=1e-6)

    # 3) Backward-compat: default 0.0 weights leave compute_objective_J identical regardless of glycan_iptm/protein_iptm
    j_base = scoring.compute_objective_J(0.5, 0.31, 0.10, 0.05, 4, 1.0, cfg_default)
    j_same = scoring.compute_objective_J(
        0.5, 0.31, 0.10, 0.05, 4, 1.0, cfg_default,
        glycan_iptm=0.85, ipsae_glycan_min=0.60, protein_iptm=0.72,
    )
    assert j_same == pytest.approx(j_base, abs=1e-12)

    # 4) Active non-zero weights on compute_objective_J and evaluate_multistate
    cfg_active = {
        **cfg_default,
        "losses": "glyco_delta",
        "loss_weights": "1.0",
        "w_glycan_iptm": 2.0,
        "w_ipsae_glycan": 1.0,
        "w_protein_iptm_pen": 1.5,
        "protein_iptm_floor": 0.15,
    }
    j_active = scoring.compute_objective_J(
        0.5, 0.31, 0.10, 0.05, 4, 1.0, cfg_active,
        glycan_iptm=0.85, ipsae_glycan_min=0.60, protein_iptm=0.72,
    )
    expected_delta = 2.0 * 0.85 + 1.0 * 0.60 - 1.5 * (0.72 - 0.15)
    assert j_active == pytest.approx(j_base + expected_delta, abs=1e-9)

    # Below protein_iptm_floor (0.10 <= 0.15) incurs 0 protein penalty
    j_below_floor = scoring.compute_objective_J(
        0.5, 0.31, 0.10, 0.05, 4, 1.0, cfg_active,
        glycan_iptm=0.85, ipsae_glycan_min=0.60, protein_iptm=0.10,
    )
    assert j_below_floor == pytest.approx(j_base + 2.0 * 0.85 + 1.0 * 0.60, abs=1e-9)

    # evaluate_multistate propagates protein_iptm & glycan_iptm into top-level extras for both single-state & glyco_delta
    ev_ms = scoring.evaluate_multistate([state_spec], {"glyco": pred_std}, None, None, cfg_active)
    assert ev_ms["glycan_iptm"] == pytest.approx(0.85, abs=1e-6)
    assert ev_ms["protein_iptm"] == pytest.approx(0.72, abs=1e-6)

    cfg_m2 = {**cfg_default, "losses": "protein_iptm,ipsae_min,plddt", "loss_weights": "2.0,1.0,0.4"}
    ev_m2 = scoring.evaluate_multistate([state_spec], {"glyco": pred_std}, None, None, cfg_m2)
    assert ev_m2["protein_iptm"] == pytest.approx(0.72, abs=1e-6)
    assert ev_m2["glycan_iptm"] == pytest.approx(0.85, abs=1e-6)


def test_evaluate_multistate_glyco_delta_plus_solubility_no_cancellation_or_inversion() -> None:
    """2-state `glyco_delta,solubility` with `loss_weights='1.0,0.45'` must equal `1.0*(-J) + 0.45*sol_glyco`."""
    specs = [
        {"name": "glyco", "weight": 1.0, "chains": [{"type": "protein", "id": "A", "mutable": False}, {"type": "protein", "id": "B", "mutable": True}]},
        {"name": "bare", "weight": -1.0, "chains": [{"type": "protein", "id": "A", "mutable": False}, {"type": "protein", "id": "B", "mutable": True}]},
    ]
    base_ctx = {
        "plddt": 0.85,
        "binder_plddt": 0.85,
        "ptm": 0.80,
        "iptm": 0.50,
        "protein_iptm": 0.12,
        "glycan_iptm": 0.65,
        "glycan_iptm_mean": 0.40,
        "pae_mean": 4.0,
        "ipae_mean": 5.0,
        "ipsae_min": 0.40,
        "ipsae_max": 0.50,
        "ipsae_glycan_min": 0.55,
        "hbonds_glycan": 6,
        "glycan_contacts_45": 18,
        "nonstem_sugars_hit": 3,
        "ch_pi_contacts": 2,
        "glyco_stereo_ok": 1,
        "sushi4_contacts": 1,
        "arm2_ctld_contacts": 0,
        "n_forbidden_aa": 0,
        "rmsd_core": 0.5,
        "rg_ratio": 1.05,
        "contact_score": 0.2,
        "ranking_score": 0.7,
        "ctld_hv25": 0,
        "ctld_ca38": 0,
        "ctld_hv_buf": 0,
        "ctld_ca_buf": 0,
        "intact_clash_ok": 1,
        "sol_loss": 0.80,
    }
    bare_ctx = {**base_ctx, "iptm": 0.15, "ipsae_min": 0.05, "sol_loss": 0.80}
    pre = {"glyco": base_ctx, "bare": bare_ctx}

    cfg_base = {
        **load_config(None),
        "losses": "glyco_delta",
        "loss_weights": "1.0",
        "w_glycan_iptm": 2.0,
        "w_ipsae_glycan": 1.0,
        "w_protein_iptm_pen": 1.5,
        "w2_delta_iptm": 0.50,
    }
    ev_gd = scoring.evaluate_multistate(specs, {}, None, None, cfg_base, precomputed_state_ctx=pre)

    cfg_45 = {**cfg_base, "losses": "glyco_delta,solubility", "loss_weights": "1.0,0.45"}
    ev_45 = scoring.evaluate_multistate(specs, {}, None, None, cfg_45, precomputed_state_ctx=pre)
    assert ev_45["loss"] == pytest.approx(ev_gd["loss"] + 0.45 * 0.80, abs=1e-9)

    # Different solubility weight scales linearly (no 1/w inversion)
    cfg_20 = {**cfg_base, "losses": "glyco_delta,solubility", "loss_weights": "1.0,0.20"}
    ev_20 = scoring.evaluate_multistate(specs, {}, None, None, cfg_20, precomputed_state_ctx=pre)
    assert ev_20["loss"] == pytest.approx(ev_gd["loss"] + 0.20 * 0.80, abs=1e-9)

    # Negative-weight bare state sol_loss must NOT cancel or perturb the positive-state solubility penalty
    pre_diff_bare = {"glyco": base_ctx, "bare": {**bare_ctx, "sol_loss": 9.99}}
    ev_diff_bare = scoring.evaluate_multistate(specs, {}, None, None, cfg_45, precomputed_state_ctx=pre_diff_bare)
    assert ev_diff_bare["loss"] == pytest.approx(ev_45["loss"], abs=1e-9)


def test_track_a_v2_m2_losses_and_lazy_homodimer_state_isolation(tmp_path: Path) -> None:
    """Verify arm2_ctld_pen, sushi4_contact_loss, glycan_avoid, anti-CTLD barrier, and lazy homodimer state scoping."""
    # 1) Exact formulas for the 3 registered M2 losses (Track A-v3 §4.3 updated arm2_ctld_pen cap=150 & normalized ctld_clash)
    assert scoring.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 0}) == pytest.approx(0.0)
    assert scoring.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 1}) == pytest.approx(0.365)
    assert scoring.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 40}) == pytest.approx(0.95)
    assert scoring.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 100}) == pytest.approx(1.85)
    assert scoring.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 150}) == pytest.approx(2.60)
    assert scoring.LOSS_REGISTRY["arm2_ctld_pen"]({"arm2_ctld_contacts": 300}) == pytest.approx(2.60)
    assert scoring.LOSS_REGISTRY["ctld_clash"]({"ctld_hv_buf": 0, "ctld_ca_buf": 0}) == pytest.approx(0.0)
    assert scoring.LOSS_REGISTRY["ctld_clash"]({"ctld_hv_buf": 20, "ctld_ca_buf": 40}) == pytest.approx(1.0)
    assert scoring.LOSS_REGISTRY["ctld_clash"]({"ctld_hv_buf": 2000, "ctld_ca_buf": 100}) == pytest.approx(2.5)

    assert scoring.LOSS_REGISTRY["sushi4_contact_loss"]({"sushi4_contacts": 0}) == pytest.approx(1.0)
    assert scoring.LOSS_REGISTRY["sushi4_contact_loss"]({"sushi4_contacts": 7}) == pytest.approx(0.5)
    assert scoring.LOSS_REGISTRY["sushi4_contact_loss"]({"sushi4_contacts": 14}) == pytest.approx(0.0)
    assert scoring.LOSS_REGISTRY["sushi4_contact_loss"]({"sushi4_contacts": 25}) == pytest.approx(0.0)

    assert scoring.LOSS_REGISTRY["glycan_avoid"]({"glycan_contacts_45": 0, "glycan_iptm": 0.0}) == pytest.approx(0.0)
    assert scoring.LOSS_REGISTRY["glycan_avoid"]({"glycan_contacts_45": 15, "glycan_iptm": 0.25}) == pytest.approx(1.25)
    assert scoring.LOSS_REGISTRY["glycan_avoid"]({"glycan_contacts_45": 50, "glycan_iptm": 0.30}) == pytest.approx(1.80)

    # 2) Anti-CTLD energy barrier from Spec Section 3 (weighted subtotal)
    def _subtotal(c: dict[str, Any]) -> float:
        return (
            2.2 * scoring.LOSS_REGISTRY["protein_iptm"](c)
            + 1.2 * scoring.LOSS_REGISTRY["ipsae_min"](c)
            + 1.2 * scoring.LOSS_REGISTRY["sushi4_contact_loss"](c)
            + 1.5 * scoring.LOSS_REGISTRY["arm2_ctld_pen"](c)
        )

    ctld_decoy = _subtotal({"protein_iptm": 0.80, "ipsae_min": 0.50, "sushi4_contacts": 0, "arm2_ctld_contacts": 40})
    s4_starter = _subtotal({"protein_iptm": 0.25, "ipsae_min": 0.10, "sushi4_contacts": 10, "arm2_ctld_contacts": 0})
    s4_winner = _subtotal({"protein_iptm": 0.75, "ipsae_min": 0.45, "sushi4_contacts": 14, "arm2_ctld_contacts": 0})
    assert ctld_decoy == pytest.approx(3.665, abs=1e-6)
    assert s4_starter == pytest.approx(3.072857, abs=1e-4)
    assert s4_winner == pytest.approx(1.210, abs=1e-6)
    assert s4_winner < s4_starter < ctld_decoy

    # 3) 2-state arm2_glyco (+1.0) + lazy homodimer (-0.35, losses='iptm'):
    #    ONLY homodimer iptm is penalized negatively; plDDT/rg/solubility/ctld_clash on homodimer are NEVER inverted.
    arm2_losses = "protein_iptm,ipsae_min,sushi4_contact_loss,arm2_ctld_pen,glycan_avoid,plddt,ctld_clash,rg,solubility"
    arm2_weights = "2.2,1.2,1.2,1.5,0.6,0.4,0.3,0.3,0.4"
    specs = [
        {
            "name": "arm2_glyco",
            "weight": 1.0,
            "lazy": False,
            "losses": arm2_losses,
            "loss_weights": arm2_weights,
            "chains": [
                {"type": "protein", "id": "A", "mutable": False, "sequence": "AAAAANAAAA"},
                {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
            ],
        },
        {
            "name": "homodimer",
            "weight": -0.35,
            "lazy": True,
            "losses": "iptm",
            "loss_weights": "1.0",
            "chains": [
                {"type": "protein", "id": "A", "mutable": True, "protomer": "B"},
                {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
            ],
        },
    ]
    arm2_ctx = {
        "plddt": 0.88,
        "binder_plddt": 0.88,
        "ptm": 0.80,
        "iptm": 0.25,
        "protein_iptm": 0.72,
        "glycan_iptm": 0.05,
        "glycan_iptm_mean": 0.02,
        "pae_mean": 4.0,
        "ipae_mean": 5.0,
        "ipsae_min": 0.45,
        "ipsae_max": 0.55,
        "ipsae_glycan_min": 0.0,
        "hbonds_glycan": 0,
        "glycan_contacts_45": 0,
        "nonstem_sugars_hit": 0,
        "ch_pi_contacts": 0,
        "glyco_stereo_ok": 1,
        "sushi4_contacts": 14,
        "arm2_ctld_contacts": 0,
        "n_forbidden_aa": 0,
        "rmsd_core": 0.0,
        "rg_ratio": 1.02,
        "contact_score": 0.1,
        "ranking_score": 0.7,
        "ctld_hv25": 0,
        "ctld_ca38": 0,
        "ctld_hv_buf": 0,
        "ctld_ca_buf": 0,
        "intact_clash_ok": 1,
        "sol_loss": 0.25,
    }
    hd_low = {**arm2_ctx, "iptm": 0.15, "plddt": 0.90, "rg_ratio": 1.0, "sol_loss": 0.10, "ctld_hv_buf": 0}
    hd_high_iptm = {**hd_low, "iptm": 0.75}
    hd_perturbed_other = {**hd_low, "plddt": 0.10, "rg_ratio": 5.0, "sol_loss": 9.99, "ctld_hv_buf": 99, "sushi4_contacts": 0}

    cfg = {**load_config(None), "losses": "iptm", "loss_weights": "1.0", "ctld_clash_weight": 0.0}
    ev_low = scoring.evaluate_multistate(specs, {}, None, None, cfg, precomputed_state_ctx={"arm2_glyco": arm2_ctx, "homodimer": hd_low})
    ev_high = scoring.evaluate_multistate(specs, {}, None, None, cfg, precomputed_state_ctx={"arm2_glyco": arm2_ctx, "homodimer": hd_high_iptm})
    ev_pert = scoring.evaluate_multistate(specs, {}, None, None, cfg, precomputed_state_ctx={"arm2_glyco": arm2_ctx, "homodimer": hd_perturbed_other})

    # Higher homodimer ipTM increases total loss by exactly (0.35 / 1.35) * (0.75 - 0.15)
    assert ev_high["loss"] - ev_low["loss"] == pytest.approx((0.35 / 1.35) * (0.75 - 0.15), abs=1e-9)
    assert ev_high["J"] < ev_low["J"]
    # Perturbing non-ipTM terms on homodimer has ZERO effect on total loss
    assert ev_pert["loss"] == pytest.approx(ev_low["loss"], abs=1e-12)

    # 4) End-to-end MCMC run with lazy homodimer using MockAF3Runner
    run_dir = tmp_path / "m2_v2_lazy_hd"
    cfg_mcmc = load_config(
        None,
        [
            f"out_dir={run_dir}",
            f"log_dir={tmp_path}",
            f"tmp_root={tmp_path}",
            "losses=iptm",
            "loss_weights=1.0",
            "steps=4",
            "lazy_bare_interval=4",
            "solubility_log=True",
            "T_init=0.05",
            "seed=31",
            "mask_mode=all",
            "exclude_aa=CP",
            "forbid_sequon=True",
        ],
    )
    cfg_mcmc["states"] = [
        {
            "name": "arm2_glyco",
            "weight": 1.0,
            "lazy": False,
            "losses": arm2_losses,
            "loss_weights": arm2_weights,
            "chains": [
                {"type": "protein", "id": "A", "mutable": False, "sequence": "AAAAANAAAA"},
                {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
                {"type": "glycan", "anchor_chain": "A", "anchor_res_1based": 6, "glycoform": "A1G0F"},
            ],
        },
        {
            "name": "homodimer",
            "weight": -0.35,
            "lazy": True,
            "losses": "iptm",
            "loss_weights": "1.0",
            "chains": [
                {"type": "protein", "id": "A", "mutable": True, "protomer": "B"},
                {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
            ],
        },
    ]
    cfg_mcmc["protomers"] = {"B": {"sequence": "VEEFGHIK"}}
    cfg_mcmc["sushi4_res_range"] = [6, 10]
    cfg_mcmc["ctld_res_range"] = [1, 5]
    runner_hd = MockAF3Runner(target_len=10)
    mcmc.run(cfg_mcmc, runner=runner_hd)
    rows = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2, 3, 4]
    assert "arm2_glyco" in rows[0]["states"] and "homodimer" in rows[0]["states"]
    assert "sol_loss" in rows[0]["states"]["arm2_glyco"]
    assert (run_dir / "best_clean_arm2_glyco.cif").exists()
    assert (run_dir / "best_clean_homodimer.cif").exists()



