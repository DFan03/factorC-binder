"""CPU unit tests for chai_hall 2-state (Glyco - Bare) MCMC & general AFhall multistate engine."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHAI_HALL_ROOT = REPO_ROOT / "scripts" / "hallucination" / "chai_hall"
DESIGN_ROOT = REPO_ROOT / "scripts" / "design"
HALL_ROOT = REPO_ROOT / "scripts" / "hallucination"

for p in (CHAI_HALL_ROOT, DESIGN_ROOT, HALL_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import n624_glyco_bench as gb  # noqa: E402
from chai_hall import glyco, mcmc, metrics, predictor, proposals, scoring, seqtools, structure  # noqa: E402
from chai_hall.config import load_config, parse_positions_1based, resolve_states  # noqa: E402
import run_chai_glyco_evolve as cli  # noqa: E402


# ---------------- Synthetic Structure Helpers ----------------
def _write_synthetic_cif(
    path: Path,
    *,
    include_glycan: bool = True,
    shift_binder_x: float = 0.0,
    core_drift: float = 0.0,
    prot_lens: tuple[int, ...] = (63, 12),
):
    """Write a minimal valid mmCIF with 1 or 2 protein chains and optional 5-sugar chain C."""
    lines = [
        "data_test",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1

    def _add(grp, el, aname, rname, cid, seqid, x, y, z, b=90.0):
        nonlocal aid
        ent = {"A": 1, "B": 2, "C": 3}.get(cid, 1)
        lseq = "." if grp == "HETATM" else str(seqid)
        lines.append(
            f"{grp} {aid} {el} {aname} . {rname} {cid} {ent} {lseq} ? "
            f"{x:.3f} {y:.3f} {z:.3f} 1.00 {b:.2f} {seqid} {rname} {cid} {aname} 1"
        )
        aid += 1

    if len(prot_lens) >= 2:
        n_a, n_b = prot_lens[0], prot_lens[1]
        for i in range(1, n_a + 1):
            rname = "ASN" if (n_a >= 51 and i == 51) else "ALA"
            x0 = (i - min(51, n_a)) * 3.8
            _add("ATOM", "N", "N", rname, "A", i, x0 - 1.2, 0.0, 0.0)
            _add("ATOM", "C", "CA", rname, "A", i, x0, 0.0, 0.0)
            _add("ATOM", "C", "C", rname, "A", i, x0 + 1.2, 0.0, 0.0)
            _add("ATOM", "O", "O", rname, "A", i, x0 + 1.2, 1.2, 0.0)
            _add("ATOM", "C", "CB", rname, "A", i, x0, 1.5, 0.0)
            if rname == "ASN":
                _add("ATOM", "C", "CG", rname, "A", i, x0, 3.0, 0.0)
                _add("ATOM", "O", "OD1", rname, "A", i, x0 - 0.8, 3.6, 0.0)
                _add("ATOM", "N", "ND2", rname, "A", i, x0 + 0.8, 3.6, 0.0)
    else:
        n_b = prot_lens[0]

    b_cid = "B" if len(prot_lens) >= 2 else "A"
    for i in range(1, n_b + 1):
        is_iface = i <= 4
        x0 = (i - 1) * 3.8 + shift_binder_x
        y0 = 5.5 if is_iface else (20.0 + i * 0.5)
        z0 = 0.0 if is_iface else core_drift
        _add("ATOM", "N", "N", "ALA", b_cid, i, x0 - 1.2, y0, z0)
        _add("ATOM", "C", "CA", "ALA", b_cid, i, x0, y0, z0)
        _add("ATOM", "C", "C", "ALA", b_cid, i, x0 + 1.2, y0, z0)
        _add("ATOM", "O", "O", "ALA", b_cid, i, x0 + 1.2, y0 + 1.2, z0)
        _add("ATOM", "C", "CB", "ALA", b_cid, i, x0, y0 - 1.2, z0)

    if include_glycan:
        sugars = [("NAG", 1), ("BMA", 2), ("MAN", 3), ("FUC", 4), ("GAL", 5)]
        for rname, sid in sugars:
            gx, gy, gz = 1.0 + sid * 1.5, 4.2, 0.0
            _add("HETATM", "C", "C1", rname, "C", sid, gx, gy, gz)
            _add("HETATM", "O", "O4", rname, "C", sid, gx + 0.9, gy + 0.5, gz)
            _add("HETATM", "O", "O5", rname, "C", sid, gx - 0.5, gy + 0.7, gz)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------- 1. Parity with n624_glyco_bench.py ----------------
def test_glyco_bench_parity():
    assert set(glyco.GLYCOFORM_TREES) == {"A1G0F", "A3G0", "A3G0F", "A4G2F"}
    for gf in ("A1G0F", "A3G0", "A3G0F", "A4G2F"):
        assert glyco.format_chai1_glycan_tree(gf) == gb.format_chai1_glycan_tree(gf)
        assert len(glyco.GLYCOFORM_TREES[gf]) == len(gb.GLYCOFORM_TREES[gf])

    assert glyco.build_chai1_covalent_restraints(624) == gb.build_chai1_covalent_restraints(624)
    assert glyco.build_chai1_covalent_restraints(51) == gb.build_chai1_covalent_restraints(51)

    t_seq = "A" * 50 + "N" + "A" * 12
    b_seq = "ADEFGHIKLMNQ"
    assert glyco.build_chai1_glyco_fasta(t_seq, 51, "A3G0F", b_seq) == gb.build_chai1_glyco_fasta(t_seq, 51, "A3G0F", b_seq)

    # Exact Dunbrack/Overath ipSAE_min parity
    rng = np.random.default_rng(7)
    pae = rng.uniform(1.0, 15.0, size=(30, 30))
    b_idx = list(range(10, 20))
    t_idx = list(range(0, 10))
    g_idx = list(range(20, 30))
    got = metrics.compute_glyco_ipsae(pae, b_idx, t_idx, g_idx, cutoff=10.0)
    ref = gb.compute_ipsae_from_pae(pae, b_idx, t_idx, g_idx, cutoff=10.0)
    assert got["glyco_ipSAE_total"] == pytest.approx(ref["glyco_ipSAE_total"])
    assert got["glyco_ipSAE_glycan"] == pytest.approx(ref["glyco_ipSAE_glycan"])


# ---------------- 2. Sugar-Preserving Structure Parsing ----------------
def test_structure_preserves_sugar_hetatms(tmp_path):
    cif = tmp_path / "glyco_complex.cif"
    _write_synthetic_cif(cif, include_glycan=True)

    # Glycan mode preserves NAG, BMA, MAN, FUC, GAL
    st_gly = structure.load_state_structure(cif, keep_glycans=True)
    assert "C" in st_gly.chains
    assert st_gly.glycan is not None
    assert st_gly.glycan.resnames == ["NAG", "BMA", "MAN", "FUC", "GAL"]
    assert len(st_gly.glycan.xyz) == 15

    cx_gly = structure.load_complex(cif, keep_glycans=True)
    assert cx_gly.glycan is not None and cx_gly.glycan.n_res == 5

    # Bare / legacy mode strips het_flag == "H"
    st_bare = structure.load_state_structure(cif, keep_glycans=False)
    assert "C" not in st_bare.chains
    assert st_bare.glycan is None


# ---------------- 3. Strict 0 Cys / 0 Pro / 0 Sequon Enforcement ----------------
def test_zero_cys_pro_sequon_enforcement(tmp_path):
    rng = np.random.default_rng(123)
    # Random sequence with forbid_sequon=True
    for _ in range(20):
        s = seqtools.random_sequence(120, rng, forbid_sequon=True)
        assert seqtools.cp_count(s) == 0
        assert seqtools.sequon_count(s) == 0

    # sample_residue must never create N-X-S/T at pos+2
    base = "AAANAATAAA"  # wait: NAT is a sequon, use AAANAA -> mutating index 5 to S or T would create NAS/NAT!
    clean_base = "AAANAAAAAA"
    for _ in range(200):
        aa = seqtools.sample_residue(rng, clean_base[5], "frequency_adjusted", seq=clean_base, pos=5, forbid_sequon=True)
        assert aa not in ("C", "P", "S", "T")

    # Mocked MPNN deliberately proposing C, P, and N-A-S sequon -> must be repaired to 0 C / 0 P / 0 sequon
    class DirtyMockMPNN:
        def sample(self, pdb_path, positions, binder_seq, seed):
            del pdb_path, seed
            s = list(binder_seq)
            if len(positions) >= 1:
                s[positions[0]] = "C"
            # Force a sequon at position 2 (N-A-S)
            s[2] = "S"
            return "".join(s)

    cfg = load_config(None, ["mutation_method=mpnn", "select_positions=random", "forbid_sequon=True", "forbid_cp=True"])
    c = mcmc.Chain(0, "c0")
    c.seq = "ANAAAAAAAA"
    c.struct = str(tmp_path / "dummy.pdb")
    c.interface_idx = [0, 1, 2, 3]
    c.plddt_res = [80.0] * 10
    cfg["_n_mut"] = 2
    for step_seed in range(30):
        p = proposals.make_proposal(rng, cfg, c, len(c.seq), mpnn=DirtyMockMPNN(), seed=step_seed)
        assert seqtools.cp_count(p["seq"]) == 0
        assert seqtools.sequon_count(p["seq"]) == 0


# ---------------- 4. Mocked Chai-1 2-State Predictor & MCMC Evolution ----------------
class _MockChaiLab:
    """Mock chai_lab.chai1 module capturing FASTA, restraints, and diffn_timesteps."""

    def __init__(self, target_seqs: dict[str, str] | None = None):
        self.calls: list[dict] = []
        self.target_seqs = target_seqs or {}

    def make_all_atom_feature_context(self, fasta_file, output_dir, constraint_path=None, **kwargs):
        fasta_txt = Path(fasta_file).read_text(encoding="utf-8")
        rst_txt = Path(constraint_path).read_text(encoding="utf-8") if constraint_path else None
        return SimpleNamespace(
            fasta_file=Path(fasta_file),
            fasta_txt=fasta_txt,
            constraint_path=constraint_path,
            rst_txt=rst_txt,
            output_dir=Path(output_dir),
            kwargs=kwargs,
        )

    def run_folding_on_context(self, ctx, output_dir, num_trunk_recycles, num_diffn_timesteps, num_diffn_samples, seed, device, low_memory=False):
        del num_trunk_recycles, seed, device, low_memory
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        has_glycan = ">glycan|" in ctx.fasta_txt

        # Parse protein entities from FASTA
        recs = []
        hdr = None
        buf = []
        for ln in ctx.fasta_txt.splitlines():
            ln = ln.strip()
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

        prot_lens = [len(seq) for h, seq in recs if h.startswith(">protein|")]
        binder_seq = [seq for h, seq in recs if h.startswith(">protein|")][-1]
        n_prot = sum(prot_lens)
        n_gly_tok = 15 if has_glycan else 0
        n_tok = n_prot + n_gly_tok

        # Score driven by interface residues (positions 0..3): 'W', 'Y', 'D', 'E' improve glyco & degrade bare!
        iface = binder_seq[:4]
        gly_bonus = sum(1 for aa in iface if aa in "WYDEHKQR") / 4.0
        bare_penalty = sum(1 for aa in iface if aa in "DE") / 4.0

        self.calls.append({
            "has_glycan": has_glycan,
            "fasta_txt": ctx.fasta_txt,
            "rst_txt": ctx.rst_txt,
            "diffn_timesteps": int(num_diffn_timesteps),
            "binder_seq": binder_seq,
        })

        cif_paths, ranking_data = [], []
        pae = np.full((num_diffn_samples, n_tok, n_tok), 8.0, dtype=float)
        plddt = np.full((num_diffn_samples, n_tok), 0.85, dtype=float)

        for s_i in range(num_diffn_samples):
            cif = out_dir / f"pred.model_idx_{s_i}.cif"
            _write_synthetic_cif(cif, include_glycan=has_glycan, prot_lens=tuple(prot_lens))
            cif_paths.append(cif)

            if len(prot_lens) >= 2:
                nt = prot_lens[0]
                if has_glycan:
                    # Lower PAE at interface when gly_bonus is higher -> higher ipSAE_min^glyco & ipTM^glyco
                    inter_pae = max(1.2, 6.0 - 4.0 * gly_bonus)
                    iptm_val = min(0.95, 0.35 + 0.45 * gly_bonus)
                    pair = np.array([
                        [0.9, iptm_val, 0.7],
                        [iptm_val, 0.9, min(0.95, 0.30 + 0.55 * gly_bonus)],
                        [0.7, min(0.95, 0.30 + 0.55 * gly_bonus), 0.9],
                    ])
                else:
                    inter_pae = min(14.0, 5.5 + 5.0 * bare_penalty + 2.0 * gly_bonus)
                    iptm_val = max(0.05, 0.45 - 0.30 * gly_bonus)
                    pair = np.array([[0.9, iptm_val], [iptm_val, 0.9]])
                pae[s_i, :nt, nt:] = inter_pae
                pae[s_i, nt:, :nt] = inter_pae
                ptm_val = 0.75 + 0.15 * gly_bonus
            else:
                iptm_val = 0.0
                ptm_val = 0.65 + 0.20 * gly_bonus
                pair = np.array([[ptm_val]])
            plddt[s_i, :] = min(0.96, 0.70 + 0.20 * gly_bonus)
            ranking_data.append(
                SimpleNamespace(
                    aggregate_score=np.array(iptm_val + ptm_val),
                    ptm_scores=SimpleNamespace(
                        complex_ptm=np.array(ptm_val),
                        interface_ptm=np.array(iptm_val),
                        per_chain_pair_iptm=pair,
                    ),
                )
            )
        return SimpleNamespace(cif_paths=cif_paths, pae=pae, plddt=plddt, ranking_data=ranking_data)


def test_predictor_2state_fasta_restraints_and_schedule(tmp_path):
    target_seq = "A" * 50 + "N" + "A" * 12
    binder_seq = "AAAA" + "GGGGGGGG"  # 12 aa
    mock_c1 = _MockChaiLab()
    cfg = load_config(None, [
        "mode=multistate_glyco_delta",
        "glycoform=A3G0F",
        "site_index=50",
        "target_n_pos_1based=51",
        "diffn_timesteps_schedule=50->200",
        "recycles=1",
    ])
    states = resolve_states(cfg, target_seq)
    pred = predictor.ChaiPredictor(target_seq, cfg, device="cpu", chai_mod=mock_c1)

    res0 = pred.score_multistate(states, binder_seq, n_samples=1, seed=1, out_dir=tmp_path / "s0", step=0, total_steps=4)
    res3 = pred.score_multistate(states, binder_seq, n_samples=1, seed=1, out_dir=tmp_path / "s3", step=3, total_steps=4)

    assert res0["diffn_timesteps"] == 50
    assert res3["diffn_timesteps"] == 200
    assert len(mock_c1.calls) == 4  # 2 states x 2 calls in same ChaiPredictor session

    gly_call = [c for c in mock_c1.calls if c["has_glycan"]][0]
    bare_call = [c for c in mock_c1.calls if not c["has_glycan"]][0]
    assert ">glycan|name=N51_A3G0F" in gly_call["fasta_txt"]
    assert glyco.format_chai1_glycan_tree("A3G0F") in gly_call["fasta_txt"]
    assert "A,N51@ND2,C,@C1,covalent" in gly_call["rst_txt"]
    assert ">glycan|" not in bare_call["fasta_txt"]
    assert bare_call["rst_txt"] is None


def test_2state_glyco_delta_mcmc_and_resume(tmp_path):
    target_seq = "A" * 50 + "N" + "A" * 12
    start_seq = "AAAA" + "VLLLIIVV"  # 12 aa: first 4 at interface (<=6 A), last 8 frozen core
    mock_c1 = _MockChaiLab()
    run_dir = tmp_path / "run_glyco"

    tmol_calls = []

    def _mock_tmol(g_cif, b_cif, n_pos_1based=51, expected_sugars=9):
        tmol_calls.append((Path(g_cif).name, Path(b_cif).name, n_pos_1based, expected_sugars))
        return {"delta_e_tmol": -4.2}

    cfg = load_config(None, [
        "mode=multistate_glyco_delta",
        "glycoform=A3G0F",
        "site_index=50",
        "target_n_pos_1based=51",
        "steps=3",
        "n_chains=1",
        "proposals_per_step=6",
        "n_samples=1",
        "T_init=0.0",
        "margin=0.0",
        "refresh_every=0",
        "mutation_method=frequency_adjusted",
        "mutation_rate=2-1",
        "diffn_timesteps_schedule=50->200",
        "tmol_mode=accepted",
        "tmol_every=1",
        "final_top_k=2",
        "final_samples=1",
        "seed=42",
    ])
    cfg["target_seq"] = target_seq
    cfg["seqs"] = [start_seq]
    cfg["run_dir"] = str(run_dir)
    cfg["log_dir"] = str(tmp_path / "logs")
    # Inject a forced Cys/Pro/Sequon proposal at step 0 to test blocking, plus an improved interface mutant
    cfg["force_proposals"] = {
        0: ["CAAA" + "VLLLIIVV", "ANAS" + "VLLLIIVV", "DYWE" + "VLLLIIVV"],
    }

    pred = predictor.ChaiPredictor(target_seq, cfg, device="cpu", chai_mod=mock_c1)
    mcmc.run(cfg, pool=pred, tmol_fn=_mock_tmol)

    assert (run_dir / "steps.jsonl").exists()
    assert (run_dir / "best_glyco.cif").exists()
    assert (run_dir / "best_bare.cif").exists()
    assert (run_dir / "proposals.tsv").exists()

    jsonl_records = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["step"] for r in jsonl_records] == [0, 1, 2]
    assert jsonl_records[0]["J"] < jsonl_records[-1]["J"] or jsonl_records[0]["accepted"] == 1
    # Core residues (positions 4..11, 0-based) must remain 100% frozen across all steps
    for rec in jsonl_records:
        assert rec["sequence"][4:] == start_seq[4:]
        assert rec["cys_cnt"] == 0 and rec["pro_cnt"] == 0 and rec["sequon_cnt"] == 0
    assert len(tmol_calls) >= 1
    assert all(call[3] == len(glyco.GLYCOFORM_TREES["A3G0F"]) for call in tmol_calls)

    # Forced C/P and N-A-S proposals must be marked BLOCKED in proposals.tsv
    props = list(csv.DictReader((run_dir / "proposals.tsv").open(encoding="utf-8"), delimiter="\t"))
    blocked_seqs = {r["sequence"] for r in props if r["status"] == "BLOCKED"}
    assert "CAAA" + "VLLLIIVV" in blocked_seqs
    assert "ANAS" + "VLLLIIVV" in blocked_seqs

    # Verify best_glyco.cif retains carbohydrate HETATMs
    st_best_g = structure.load_state_structure(run_dir / "best_glyco.cif", keep_glycans=True)
    assert st_best_g.glycan is not None and st_best_g.glycan.n_res == 5

    # Clean resume from step 3 -> 5
    cfg_resume = dict(cfg, steps=5, force_proposals=None)
    pred2 = predictor.ChaiPredictor(target_seq, cfg_resume, device="cpu", chai_mod=mock_c1)
    mcmc.run(cfg_resume, pool=pred2, tmol_fn=_mock_tmol)

    jsonl_resumed = [json.loads(ln) for ln in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["step"] for r in jsonl_resumed] == [0, 1, 2, 3, 4]
    assert json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))["step_done"] == 4
    assert (run_dir / "best_glyco.cif").exists() and (run_dir / "best_bare.cif").exists()


# ---------------- 5. General AFhall N-State Hallucination & Parity Config ----------------
def test_general_afhall_monomer_dual_and_custom_loss(tmp_path):
    # Custom @register_loss plugin test
    @scoring.register_loss("custom_unit_term")
    def _custom_term(t):
        return 1.0 - float(t["plddt"])

    spec = scoring.parse_loss("plddt,custom_unit_term", "1,1")
    assert scoring.loss_value({"plddt": 0.8}, spec) == pytest.approx(0.2)

    # 1-state monomer AFhall run
    mock_c1 = _MockChaiLab()
    cfg_mono = load_config(None, [
        "mode=multistate",
        "target_pdb=null",
        "binder_length=12",
        "steps=3",
        "proposals_per_step=3",
        "n_samples=1",
        "T_init=0.0",
        "margin=0.0",
        "refresh_every=0",
        "mutation_method=frequency_adjusted",
        "select_positions=random",
        "loss=dual",
        "loss_weights=1",
        "final_top_k=1",
        "final_samples=1",
        "seed=7",
    ])
    cfg_mono["run_dir"] = str(tmp_path / "mono_run")
    cfg_mono["log_dir"] = str(tmp_path / "logs")
    pred_mono = predictor.ChaiPredictor("", cfg_mono, device="cpu", chai_mod=mock_c1)
    mcmc.run(cfg_mono, pool=pred_mono)
    assert (tmp_path / "mono_run" / "best_monomer.cif").exists()

    # 2-state AFhall parity config (AB_pos +, AA_neg -)
    parity_yaml = CHAI_HALL_ROOT / "config_afhall_parity_example.yaml"
    cfg_par = load_config(str(parity_yaml), [
        "steps=2",
        "proposals_per_step=2",
        "n_samples=1",
        "final_top_k=1",
        "final_samples=1",
    ])
    cfg_par["run_dir"] = str(tmp_path / "parity_run")
    cfg_par["log_dir"] = str(tmp_path / "logs")
    pred_par = predictor.ChaiPredictor("", cfg_par, device="cpu", chai_mod=mock_c1)
    mcmc.run(cfg_par, pool=pred_par)
    assert (tmp_path / "parity_run" / "best_AB_pos.cif").exists()
    assert (tmp_path / "parity_run" / "best_AA_neg.cif").exists()
    assert (tmp_path / "parity_run" / "best_BB_neg.cif").exists()
    assert (tmp_path / "parity_run" / "steps.jsonl").exists()


# ---------------- 6. CLI & Explicit 1-based Mutable Positions ----------------
def test_cli_dry_run_and_explicit_positions(tmp_path, capsys):
    assert parse_positions_1based("1-3,6") == [0, 1, 2, 5]
    gly_yaml = CHAI_HALL_ROOT / "config_glyco_delta_example.yaml"
    rc = cli.main([
        "--config", str(gly_yaml),
        "--glycoform", "A4G2F",
        "--target-seq", "A" * 50 + "N" + "A" * 12,
        "--mutable-positions", "1-4",
        "--diffn-schedule", "50->200",
        "--run-dir", str(tmp_path / "cli_dry"),
        "--dry-run",
    ])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["mode"] == "multistate_glyco_delta"
    assert captured["glycoform"] == "A4G2F"
    assert captured["freeze_core"] is True
    assert captured["states"] == ["glyco", "bare"]


def test_argon_fixes_tmol_sugars_rejected_cys_and_unequal_interface(tmp_path):
    # 1) expected_sugars matches GLYCOFORM_TREES[A4G2F] = 12 in both step & final tmol_fn calls
    target_seq = "A" * 50 + "N" + "A" * 12
    start_seq = "AAAA" + "VLLLIIVV"
    mock_c1 = _MockChaiLab()
    seen_sugars = []

    def _tmol_a4g2f(g_cif, b_cif, n_pos_1based=51, expected_sugars=9):
        del g_cif, b_cif, n_pos_1based
        seen_sugars.append(expected_sugars)
        return {"delta_e_tmol": -3.1}

    cfg = load_config(None, [
        "mode=multistate_glyco_delta",
        "glycoform=A4G2F",
        "site_index=50",
        "steps=1",
        "n_chains=1",
        "proposals_per_step=1",
        "n_samples=1",
        "T_init=0.0",
        "margin=100.0",  # force rejection on step 0 so rejected-step logging runs too
        "refresh_every=0",
        "mutation_method=frequency_adjusted",
        "tmol_mode=accepted",
        "tmol_every=1",
        "final_top_k=1",
        "final_samples=1",
        "seed=11",
    ])
    cfg["target_seq"] = target_seq
    cfg["seqs"] = [start_seq]
    cfg["run_dir"] = str(tmp_path / "run_a4g2f")
    cfg["log_dir"] = str(tmp_path / "logs")
    pred = predictor.ChaiPredictor(target_seq, cfg, device="cpu", chai_mod=mock_c1)
    mcmc.run(cfg, pool=pred, tmol_fn=_tmol_a4g2f)
    assert seen_sugars and all(n == 12 for n in seen_sugars)

    # 2) Rejected-step cys_cnt logs Cys count only (never Pro count) across seq_vars
    cfg_rej = load_config(None, [
        "mode=multistate",
        "target_pdb=null",
        "steps=1",
        "proposals_per_step=1",
        "n_samples=1",
        "T_init=0.0",
        "margin=100.0",
        "refresh_every=0",
        "mutation_method=frequency_adjusted",
        "select_positions=random",
        "loss=dual",
        "loss_weights=1",
        "forbid_cp=false",
        "forbid_sequon=false",
        "final_top_k=1",
        "final_samples=1",
        "seed=13",
    ])
    cfg_rej["seq_vars"] = {"A": "APAAAAAAAA", "B": "AGAAAAAAAA"}
    cfg_rej["states"] = [
        {
            "name": "AB",
            "weight": 1.0,
            "binder_chain": "B",
            "target_chain": "A",
            "entities": [
                {"type": "protein", "name": "A", "seq_ref": "A"},
                {"type": "protein", "name": "B", "seq_ref": "B"},
            ],
        }
    ]
    cfg_rej["run_dir"] = str(tmp_path / "run_rej")
    cfg_rej["log_dir"] = str(tmp_path / "logs")
    pred_rej = predictor.ChaiPredictor("", cfg_rej, device="cpu", chai_mod=mock_c1)
    mcmc.run(cfg_rej, pool=pred_rej)
    rej_rec = json.loads((tmp_path / "run_rej" / "steps.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rej_rec["accepted"] == 0
    assert rej_rec["cys_cnt"] == 0
    assert rej_rec["pro_cnt"] == 1

    # 3) Unequal-length seq_vars with select_positions=interface / interface_plddt never raises IndexError
    c = mcmc.Chain(0, "unequal")
    c.seq_vars = {"A": "A" * 10, "B": "G" * 25}
    c.seq = c.seq_vars["A"]
    c.interface_idx = [18, 22, 24]
    c.plddt_res = [0.85] * 25
    rng = np.random.default_rng(5)
    for m_sel in ("interface", "interface_plddt"):
        cfg_u = load_config(None, [
            "mutation_method=frequency_adjusted",
            f"select_positions={m_sel}",
            "p_nonint=0.0",
        ])
        cfg_u["_n_mut"] = 2
        seen_vars = set()
        for k in range(30):
            prop = mcmc._propose_for_chain(rng, cfg_u, c, mpnn=None, seed_val=k)
            seen_vars.add(prop["var_name"])
            assert len(prop["seq_vars"]["A"]) == 10 and len(prop["seq_vars"]["B"]) == 25
            assert all(0 <= p < len(prop["seq_vars"][prop["var_name"]]) for p in prop["positions"])
        assert seen_vars == {"A", "B"}

    # Direct proposals.select_positions guard when interface_idx has out-of-range indices
    pos_safe = proposals.select_positions(rng, 2, 10, [18, 22, 24], plddt_res=[0.8] * 25, method="interface_plddt")
    assert len(pos_safe) == 2 and all(0 <= p < 10 for p in pos_safe)

