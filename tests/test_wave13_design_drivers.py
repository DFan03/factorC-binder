"""Non-mocked unit tests for Wave 13 parallel CPU-validated design drivers (Track 3 Wave 2A & Track 4C)."""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts/hallucination") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts/hallucination"))

from af3_hall import structure
from glyco_binders.scripts import run_wave13_track3_1afb_monomer_anchor as t3
from glyco_binders.scripts import run_wave13_track4c_chpi_hbnet as t4c


FULL_BARE_CIF = REPO_ROOT / "colab/inputs/full_bare_model.cif"
S4S5_RAW_CUTSCAR_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
S4S5_8SER_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_mature.fasta"
S4S5_8SER_MSA_JSON = REPO_ROOT / "glyco_binders/inputs/sushi4_5_549_726_8ser_unpaired_msa.json"


# ---------------------------------------------------------------------------
# Track 3 Wave 2A: Monomeric 1AFB + Sushi 4 Anchor Maturation
# ---------------------------------------------------------------------------


def test_1afb_inspect_dimer_and_freeze_masks() -> None:
    site = t3.inspect_1afb_monomer_anchor_site(full_bare_cif=FULL_BARE_CIF)
    assert site["len"] == 154
    assert len(site["wt_seq"]) == 154
    assert site["dimer_ab_atom_pairs_5A"] == 691
    assert len(site["dimer_interface_resids"]) == 37

    # Mandatory structural/ligand freezes
    assert site["cys_freeze"] == [56, 128, 142, 150]
    assert site["cis_pro_pos"] == 114
    assert 114 in site["pro_freeze"]
    assert set([48, 66, 114, 153]).issubset(set(site["pro_freeze"]))
    assert len(site["ca2_freeze_65A"]) >= 18
    assert len(site["glycan_freeze_65A"]) >= 15

    frozen = set(site["frozen_resids"])
    assert set(site["ca2_freeze_65A"]).issubset(frozen)
    assert set(site["glycan_freeze_65A"]).issubset(frozen)
    assert set(site["cys_freeze"]).issubset(frozen)
    assert set(site["pro_freeze"]).issubset(frozen)

    mutable = set(site["mutable_dimer_resids"])
    assert len(mutable & frozen) == 0
    # Hydrophobic coiled-coil dimer seam is exposed for polar/charged breaking
    assert {2, 6, 9, 13, 16, 20, 22, 26, 29}.issubset(mutable)

    # Sushi 4 rim [599..608] + zero cut-scar / full-bare clashes
    mature_rim = set(site["sushi4_rim_target_mature"])
    assert len(mature_rim & set(range(597, 609))) > 0
    assert len(mature_rim & set(range(599, 609))) > 0
    assert site["cut_scar_8ser_contacts"] == []
    assert site["full_bare_clash_3A"] == 0
    assert len(site["unlocked_rim_resids"]) >= 2


def test_1afb_design_variants_freeze_integrity_and_mpnn_cmd(tmp_path: Path) -> None:
    assert t3.DEFAULT_GPU_LOCK_PATH == Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
    site = t3.inspect_1afb_monomer_anchor_site(full_bare_cif=FULL_BARE_CIF)
    wt_seq = site["wt_seq"]

    for count in (16, 20, 24):
        vars_default = t3.design_1afb_monomer_variants(site, n_variants=count, include_rim_tuning=False)
        assert len(vars_default) == count
        seqs = {v["sequence"] for v in vars_default}
        assert len(seqs) == count
        frozen = set(site["frozen_resids"])
        for v in vars_default:
            mut_pos = {i + 1 for i, (a, b) in enumerate(zip(site["wt_seq"], v["sequence"])) if a != b}
            assert len(mut_pos) >= 4
            assert len(mut_pos & frozen) == 0
            assert v["cys_resids"] == [56, 128, 142, 150]
            assert v["pro_resids"] == [48, 66, 114, 153]
            assert v["n_sequons"] == 0
            assert v["hygiene_ok"] is True
            assert v["stge_pct"] <= 30.0
            assert v["hyd_core_pct"] >= 25.0
            assert v["has_rim_mutations"] is False

    # Opt-in Sushi 4 rim H-bond tuning preserves Ca2+/GAL/Cys/Pro/core locks
    vars_rim = t3.design_1afb_monomer_variants(site, n_variants=20, include_rim_tuning=True)
    assert len(vars_rim) == 20
    rim_variants = [v for v in vars_rim if v["has_rim_mutations"]]
    assert len(rim_variants) >= 4
    strict_rim_protected = (
        set(site["ca2_freeze_65A"])
        | set(site["glycan_freeze_65A"])
        | set(site["cys_freeze"])
        | set(site["pro_freeze"])
        | set(site["hyd_core_freeze"])
    )
    for v in rim_variants:
        mut_pos = {i + 1 for i, (a, b) in enumerate(zip(site["wt_seq"], v["sequence"])) if a != b}
        assert len(mut_pos & strict_rim_protected) == 0
        assert len(mut_pos & set(site["unlocked_rim_resids"])) >= 1
        assert v["hygiene_ok"] is True
        assert v["stge_pct"] <= 30.0
        assert v["hyd_core_pct"] >= 25.0

    with pytest.raises(ValueError):
        t3.design_1afb_monomer_variants(site, n_variants=15)
    with pytest.raises(ValueError):
        t3.design_1afb_monomer_variants(site, n_variants=25)

    cmd = t3.build_1afb_ligandmpnn_cmd(
        pdb_path=Path("/tmp/in.pdb"),
        out_folder=Path("/tmp/out"),
        fixed_positions_1based=site["fixed_positions_dimer_only"],
    )
    omit_idx = cmd.index("--omit_AA")
    assert cmd[omit_idx + 1] == "CP"
    fixed_idx = cmd.index("--fixed_residues")
    fixed_tokens = set(cmd[fixed_idx + 1].split())
    for must_fix in (
        set(site["ca2_freeze_65A"])
        | set(site["glycan_freeze_65A"])
        | set(site["cys_freeze"])
        | {site["cis_pro_pos"]}
    ):
        assert f"B{must_fix}" in fixed_tokens

    # Hard W11-53 gate rejection on adversarial LigandMPNN candidates inside mutable dimer surface
    hi_stge_chars = list(wt_seq)
    for p in (2, 3, 5, 6, 9, 10, 12, 13):  # adds S/E on valid surface to push STGE > 30% cleanly (0/0/0)
        hi_stge_chars[p - 1] = "E" if p % 2 == 0 else "S"
    hi_stge_mpnn = "".join(hi_stge_chars)
    assert t3.compute_sequence_w11_53_hygiene(hi_stge_mpnn)["stge_ok"] is False

    lo_hyd_chars = list(wt_seq)
    for idx, p in enumerate((2, 6, 9, 13, 16, 20, 22, 26, 29)):  # drops VILMFWY from 29.22% to 23.38% (< 25%)
        lo_hyd_chars[p - 1] = ("D", "K", "R")[idx % 3]
    lo_hyd_mpnn = "".join(lo_hyd_chars)
    assert t3.compute_sequence_w11_53_hygiene(lo_hyd_mpnn)["hyd_core_ok"] is False

    clean_chars = list(wt_seq)
    for p, aa in ((2, "D"), (6, "K"), (13, "R"), (22, "D")):
        clean_chars[p - 1] = aa
    clean_mpnn = "".join(clean_chars)

    vars_mpnn = t3.design_1afb_monomer_variants(
        site,
        n_variants=16,
        mpnn_candidates=[hi_stge_mpnn, lo_hyd_mpnn, clean_mpnn],
    )
    accepted_seqs = {v["sequence"] for v in vars_mpnn}
    assert hi_stge_mpnn not in accepted_seqs
    assert lo_hyd_mpnn not in accepted_seqs
    assert clean_mpnn in accepted_seqs

    # LigandMPNN input PDB MUST preserve fixed Chain A (Sushi 4-5) alongside Chain B, glycans, and 2x CA
    ctx_pdb = t3._write_1afb_monomer_ligand_pdb(t3.DEFAULT_1AFB_S4S5_CIF, tmp_path / "1afb_ctx.pdb")
    cx_ctx = structure.load_structure(
        ctx_pdb, target_chain="A", binder_chain="B", glycan_chain_ids=t3.A3G3F_CHAINS
    )
    assert cx_ctx.target.n_res == 178
    assert cx_ctx.binder.n_res == 154
    assert len(cx_ctx.glycan_chains) == len(t3.A3G3F_CHAINS)
    assert "O" in cx_ctx.all_chains and "P" in cx_ctx.all_chains

    # Parse LigandMPNN A(178):B(154) FASTA selecting Chain B (154 aa) cleanly
    mpnn_fa = tmp_path / "mpnn_out.fa"
    a_seq = "A" * 178
    mpnn_fa.write_text(f">nat\n{a_seq}:{wt_seq}\n>d1\n{a_seq}:{clean_mpnn}\n>d2\n{a_seq}/{clean_mpnn}\n", encoding="utf-8")
    assert t3._parse_1afb_mpnn_chain_b_seqs(mpnn_fa) == [wt_seq, clean_mpnn, clean_mpnn]


def test_1afb_colab_bundle_cut_scar_and_w10_05_msa_masking(tmp_path: Path) -> None:
    site = t3.inspect_1afb_monomer_anchor_site(full_bare_cif=FULL_BARE_CIF)
    wt_seq = site["wt_seq"]
    variants = t3.design_1afb_monomer_variants(site, n_variants=16)[:2]
    v0 = variants[0]
    v0_seq = v0["sequence"]
    mut_cols_0based = [i for i, (a, b) in enumerate(zip(wt_seq, v0_seq)) if a != b]
    assert len(mut_cols_0based) >= 4

    # W10-05 homolog masking check with multi-row A3M (including lowercase insertions)
    homolog_raw = "".join("A" if c not in "CP" else c for c in wt_seq)
    homolog_with_ins = homolog_raw[:10] + "xyz" + homolog_raw[10:]
    msa_json = tmp_path / "1afb_multi_msa.json"
    msa_json.write_text(
        json.dumps(
            {
                "sequences": [
                    {
                        "protein": {
                            "id": "A",
                            "sequence": wt_seq,
                            "unpairedMsa": f">query\n{wt_seq}\n>hom1\n{homolog_with_ins}\n",
                        }
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    unpaired, paired, tpls = t3.load_1afb_template_and_msa_fields(
        v0_seq,
        wt_seq=wt_seq,
        msa_json_1afb=msa_json,
    )
    assert paired == ""
    assert len(tpls) >= 1 and "mmcif" in tpls[0]
    lines = [ln for ln in unpaired.splitlines() if ln.strip()]
    assert lines[0] == ">query"
    assert lines[1] == v0_seq
    assert lines[2] == ">hom1"
    hom_upper = "".join(ch for ch in lines[3] if not ch.islower())
    hom_ins = "".join(ch for ch in lines[3] if ch.islower())
    assert hom_ins == "xyz"
    assert len(hom_upper) == len(wt_seq)
    for col0 in mut_cols_0based:
        assert hom_upper[col0] == "-"
    # Unmutated column retains homolog amino acid (e.g., cis-Pro114 -> 0-based 113)
    assert hom_upper[113] == wt_seq[113]

    # Cut-scar rejection on raw 549..632 crop (both via load_cut_scar_clean_s4s5_8ser and direct helper)
    with pytest.raises(ValueError):
        t3.load_cut_scar_clean_s4s5_8ser(
            s4s5_fasta=S4S5_RAW_CUTSCAR_FASTA,
            s4s5_msa_json=S4S5_8SER_MSA_JSON,
            full_bare_cif=FULL_BARE_CIF,
        )
    with pytest.raises(ValueError):
        structure.assert_target_cut_scar_clean(
            target_fasta=S4S5_RAW_CUTSCAR_FASTA,
            full_bare_cif=FULL_BARE_CIF,
            crop_range=(549, 632),
            glycan_site_residue=51,
            glycoform="A3G3F",
        )

    # Full 5-arm <=480-token Colab bundle emission (2 variants * 5 arms = 10 isolated JSONs)
    bundle = t3.emit_1afb_monomer_colab_bundle(
        variants,
        out_dir=tmp_path,
        wt_seq=wt_seq,
        s4s5_fasta=S4S5_8SER_FASTA,
        s4s5_msa_json=S4S5_8SER_MSA_JSON,
        full_bare_cif=FULL_BARE_CIF,
        seed=101,
    )
    bundle_dir = Path(bundle["bundle_dir"])
    assert bundle_dir == tmp_path / "colab_l4"
    assert bundle["n_variants"] == 2
    assert bundle["n_colab_jsons"] == 10
    assert bundle["max_tokens"] == 480
    assert bundle["cut_scar_preflight"]["checked"] is True

    files_in_bundle = sorted(bundle_dir.iterdir())
    assert len(files_in_bundle) == 10
    assert all(p.suffix == ".json" for p in files_in_bundle)

    jobs = json.loads((tmp_path / "colab_l4_jobs.json").read_text(encoding="utf-8"))
    assert len(jobs) == 10
    tokens_by_arm: dict[str, int] = {}
    for job in jobs:
        tokens_by_arm[job["arm"]] = job["tokens"]
        payload = json.loads(Path(job["json"]).read_text(encoding="utf-8"))
        ca_entries = [s["ligand"] for s in payload["sequences"] if "ligand" in s and s["ligand"].get("ccdCodes") == ["CA"]]
        bonded_glycans = [b for b in payload.get("bondedAtomPairs", [])]
        if job["arm"] == "apo_2ca":
            assert len(ca_entries) == 2
            assert len(bonded_glycans) == 0
        elif job["arm"] == "2xhd_4ca":
            assert len(ca_entries) == 4
            assert len(bonded_glycans) == 0
        elif job["arm"] == "s4s5_8ser_pos_2ca":
            assert len(ca_entries) == 2
            assert len(bonded_glycans) > 0
            s4s5_msa = payload["sequences"][0]["protein"]["unpairedMsa"]
            msa_seqs = [ln.strip() for ln in s4s5_msa.splitlines() if ln.strip() and not ln.startswith(">")]
            assert len(msa_seqs) >= 2300
            assert len(msa_seqs[0]) == 178
            # Verify W10-05 8x SER positions masked as '-' across homologs (e.g. 1-based pos 16 -> idx 15)
            hom_upper_s4 = "".join(c for c in msa_seqs[1] if not c.islower())
            for pos1 in (16, 21, 24, 25, 75, 151, 152, 178):
                assert hom_upper_s4[pos1 - 1] == "-"
        elif job["arm"] == "s4s5_8ser_0ca_edta":
            assert len(ca_entries) == 0
            assert len(bonded_glycans) > 0
        elif job["arm"] == "s4s5_8ser_bare_2ca":
            assert len(ca_entries) == 2
            assert len(bonded_glycans) == 0

    assert tokens_by_arm == {
        "apo_2ca": 156,
        "2xhd_4ca": 312,
        "s4s5_8ser_pos_2ca": 480,
        "s4s5_8ser_0ca_edta": 478,
        "s4s5_8ser_bare_2ca": 334,
    }


def test_1afb_dry_check_and_run_pipeline_skip_mpnn(tmp_path: Path) -> None:
    def _make_args(out_dir: Path, *, unlock_rim: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            dry_check=False,
            run=True,
            n_variants=16,
            unlock_rim_hbond=unlock_rim,
            run_ligandmpnn=False,
            out_dir=out_dir,
            cif_2xhd=t3.DEFAULT_1AFB_2XHD_CIF,
            data_json_1afb=t3.DEFAULT_1AFB_2XHD_DATA_JSON,
            cif_s4s5=t3.DEFAULT_1AFB_S4S5_CIF,
            cif_1afb=t3.DEFAULT_1AFB_CIF,
            msa_json_1afb=None,
            s4s5_fasta=S4S5_8SER_FASTA,
            s4s5_msa_json=S4S5_8SER_MSA_JSON,
            full_bare_cif=FULL_BARE_CIF,
            mpnn_py=t3.DEFAULT_MPNN_PY,
            mpnn_dir=t3.DEFAULT_MPNN_DIR,
            lig_ckpt=t3.DEFAULT_LIG_MPNN_CKPT,
            sc_ckpt=t3.DEFAULT_SC_MPNN_CKPT,
            gpu_lock=tmp_path / "gpu.lock",
            seed=101,
            force=False,
        )

    dry_def = t3.run_dry_check(_make_args(tmp_path / "dry1", unlock_rim=False))
    assert dry_def["status"] == "WAVE13_TRACK3_1AFB_MONOMER_DRY_CHECK_PASS"
    assert dry_def["n_variants"] == 16
    assert dry_def["n_stge_ok"] == 16
    assert dry_def["n_hyd_core_ok"] == 16
    assert "B123" in dry_def["ligandmpnn_cmd_preview"]
    assert "B143" in dry_def["ligandmpnn_cmd_preview"]

    dry_rim = t3.run_dry_check(_make_args(tmp_path / "dry2", unlock_rim=True))
    assert dry_rim["status"] == "WAVE13_TRACK3_1AFB_MONOMER_DRY_CHECK_PASS"
    assert "B123" not in dry_rim["ligandmpnn_cmd_preview"]
    assert "B143" not in dry_rim["ligandmpnn_cmd_preview"]

    run_dir = tmp_path / "run_1afb"
    manifest = t3.run_pipeline(_make_args(run_dir, unlock_rim=False))
    assert manifest["status"] == "WAVE13_TRACK3_1AFB_MONOMER_READY"
    assert (run_dir / ".done_wave13_track3_1afb").exists()
    assert (run_dir / "variants.json").exists()
    assert (run_dir / "colab_l4").is_dir()
    assert len(list((run_dir / "colab_l4").glob("*.json"))) == 16 * 5

    # Resumability without --force returns saved manifest cleanly
    resumed = t3.run_pipeline(_make_args(run_dir, unlock_rim=False))
    assert resumed["completed_utc"] == manifest["completed_utc"]


# ---------------------------------------------------------------------------
# Track 4C: CH-pi-Seeded + HBNet + apo_glycan + W11-53
# ---------------------------------------------------------------------------


def test_track4c_apo_glycan_clusters_and_grafting(tmp_path: Path) -> None:
    assert t4c.DEFAULT_GPU_LOCK_PATH == Path("<DATA_ROOT>/tmp/wave12_gpu.lock")
    ros_env = t4c._rosetta_worker_env({})
    assert ros_env["CUDA_VISIBLE_DEVICES"] == ""
    assert ros_env["OMP_NUM_THREADS"] == "1"
    assert ros_env["OPENBLAS_NUM_THREADS"] == "1"
    assert ros_env["MKL_NUM_THREADS"] == "1"
    assert ros_env["NUMEXPR_NUM_THREADS"] == "1"

    clusters = t4c.load_apo_glycan_clusters()
    assert len(clusters) == 5
    assert [c["cluster_id"] for c in clusters] == [f"cluster_{i:02d}" for i in range(1, 6)]
    for cl in clusters:
        assert Path(cl["pdb_path"]).exists()
        assert cl["population_weight"] > 0.0
    assert pytest.approx(sum(c["population_weight"] for c in clusters), abs=0.02) == 1.0

    smap = structure.load_full_bare_steric_map(
        FULL_BARE_CIF, s4_range=(549, 614), exclude_ranges=((549, 726),)
    )
    bb001_cif = t4c.TRACK4C_SCAFFOLDS["t4b_a2_step26_unanchored_bb001_nat"]["cif_path"]
    cx_nat, meta_nat = t4c.build_cluster_grafted_complex(bb001_cif, cluster_pdb=None, full_bare_map=smap)
    assert meta_nat["align_mode"] == "native"
    assert meta_nat["graft_qc_pass"] is True
    assert len(cx_nat.glycan_chains) == len(t4c.A3G3F_CHAINS)

    # Clusters 01..04 align via glycan_stem passing Chain A/B, A/glycan, N51:ND2-C:C1, and FullBare QC + C2N/CME/O2N->C7/C8/O7
    canonical_resnames = {"NAG", "BMA", "MAN", "GAL", "SIA", "FUC"}
    stem_aligned = 0
    for cl in clusters[:4]:
        cx_g, meta_g = t4c.build_cluster_grafted_complex(
            bb001_cif, cluster_pdb=cl["pdb_path"], full_bare_map=smap
        )
        assert meta_g["min_bb_glycan_dist_A"] >= 2.0
        assert meta_g["ab_clash_free"] is True and meta_g["ab_min_dist_A"] >= 2.2
        assert meta_g["a_gly_clash_free"] is True and meta_g["a_non51_gly_min_dist_A"] >= 2.2
        assert meta_g["glycosidic_bond_ok"] is True and meta_g["n51_nd2_c1_dist_A"] < 2.0
        assert meta_g["full_bare_ok"] is True and meta_g["full_bare_clash_3A"] == 0
        assert meta_g["graft_qc_pass"] is True
        if meta_g["align_mode"] == "glycan_stem":
            stem_aligned += 1
        for cid, ch in cx_g.glycan_chains.items():
            assert set(ch.resnames).issubset(canonical_resnames)
            anames = {a.strip() for a in ch.atom_names}
            assert not ({"C2N", "CME", "O2N"} & anames)
            if cid in ("C", "D", "I", "J", "K"):
                assert {"C7", "C8", "O7"}.issubset(anames)
    assert stem_aligned >= 3

    # Verify Rosetta input PDB canonicalization on raw GLYCAM apo_glycan_cluster_01.pdb preserves exact PDB columns
    raw_cl1 = clusters[0]["pdb_path"]
    ros_in_pdb = tmp_path / "cluster_01_ros_in.pdb"
    t4c._canonicalize_rosetta_sugar_input_pdb(raw_cl1, ros_in_pdb)
    raw_lines = raw_cl1.read_text(encoding="utf-8").splitlines()
    canon_lines = ros_in_pdb.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == len(canon_lines)
    converted_tags: set[str] = set()
    for rln, cln in zip(raw_lines, canon_lines):
        if (rln.startswith("ATOM") or rln.startswith("HETATM")) and len(rln) >= 22 and rln[21] in set(t4c.A3G3F_CHAINS):
            assert len(cln) == len(rln)
            assert cln[20:] == rln[20:]  # chain + coords untouched
            assert cln[12:16].strip() not in ("C2N", "CME", "O2N")
            assert cln[17:20].strip() not in ("UYB", "4YB", "0FA", "VMB", "YMA", "2MA", "0LB", "BMA")
            if rln[12:16].strip() in ("C2N", "CME", "O2N"):
                converted_tags.add(cln[12:16])
    assert converted_tags == {" C7 ", " C8 ", " O7 "}


def test_track4c_chpi_slots_seeding_mpnn_and_rosetta_xml() -> None:
    clusters = t4c.load_apo_glycan_clusters()
    bb001_cif = t4c.TRACK4C_SCAFFOLDS["t4b_a2_step26_unanchored_bb001_nat"]["cif_path"]
    a2_cif = t4c.TRACK4C_SCAFFOLDS["a2_step26"]["cif_path"]

    cx_bb, _ = t4c.build_cluster_grafted_complex(bb001_cif, cluster_pdb=clusters[0]["pdb_path"])
    face_bb = t4c.identify_ch_pi_sugar_face_candidates(cx_bb)
    assert len(face_bb["candidates"]) >= 1
    polar_set = set(face_bb["polar_hbond_anchors"])
    core_set = set(face_bb["core_protected"])
    for cand in face_bb["candidates"]:
        assert cand["resid"] not in polar_set
        assert cand["resid"] not in core_set
        assert cand["face_alignment"] >= 0.35

    seeded = t4c.seed_ch_pi_wy_variants(
        cx_bb,
        face_bb,
        scaffold_id="t4b_a2_step26_unanchored_bb001_nat",
        cluster_id="cluster_01",
        max_variants=4,
    )
    assert len(seeded) >= 2
    for sv in seeded:
        assert any(m.endswith(("W", "Y")) for m in sv["mutations"])
        assert len(sv["ch_pi_seeded_resids"]) >= 1
        assert sv["hygiene_000"] == "0/0/0"
        assert sv["hygiene_ok"] is True
        assert sv["hyd_core_pct"] >= 25.0
        assert sv["stge_pct"] <= 30.0
        assert sv["w11_53_seq_pass"] is True

    # Also verify existing Trp/Tyr lead A2_step26 yields pyranose-face candidates
    cx_a2, _ = t4c.build_cluster_grafted_complex(a2_cif, cluster_pdb=None)
    face_a2 = t4c.identify_ch_pi_sugar_face_candidates(cx_a2)
    assert len(face_a2["candidates"]) >= 1

    # LigandMPNN CLI flags
    cmd = t4c.build_track4c_ligandmpnn_cmd(
        pdb_path=Path("/tmp/seed.pdb"),
        out_folder=Path("/tmp/mpnn_out"),
        fixed_positions_1based=[1, 2, 10],
    )
    assert cmd[cmd.index("--bias_AA") + 1].startswith("W:2.5,Y:2.0")
    assert cmd[cmd.index("--omit_AA") + 1] == "CP"
    assert cmd[cmd.index("--chains_to_design") + 1] == "B"
    assert cmd[cmd.index("--fixed_residues") + 1] == "B1 B2 B10"

    # Rosetta -include_sugars HBNet + FastDesign XML with W/Y lock
    seeded_res = seeded[0]["ch_pi_seeded_resids"]
    xml_str = t4c.build_track4c_hbnet_fastdesign_xml(ch_pi_seeded_resids=seeded_res)
    root = ET.fromstring(xml_str)
    assert root.tag == "ROSETTASCRIPTS"
    assert 'name="chpi_wy_lock"' in xml_str
    assert "<RestrictToRepackingRLT/>" in xml_str
    assert "<HBNet " in xml_str
    assert "<FastDesign " in xml_str
    assert "<BuriedUnsatHbonds " in xml_str
    assert "no_cys_pro" in xml_str
    for rid in seeded_res:
        assert f"{rid}B" in xml_str

    # LigandMPNN post-filter MUST enforce >= 1 W/Y specifically at seeded sugar-face pocket positions
    wt_bb = "".join(t4c.AA3_TO_1.get(str(r).upper(), "X") for r in cx_bb.binder.resnames)
    pocket_rids = [int(c["resid"]) for c in face_bb["candidates"]]
    non_pocket_rid = next(
        i + 1 for i, aa in enumerate(wt_bb) if (i + 1) not in pocket_rids and aa not in ("W", "Y")
    )
    away_chars = list(wt_bb)
    away_chars[non_pocket_rid - 1] = "W"
    away_wy_seq = "".join(away_chars)

    pocket_ok_seq = seeded[0]["sequence"]
    dirty_cys_chars = list(pocket_ok_seq)
    dirty_cys_chars[0] = "C"
    dirty_cys_seq = "".join(dirty_cys_chars)

    filtered = t4c.filter_mpnn_chpi_candidates(
        [
            {"mpnn_id": "1", "sequence": wt_bb},
            {"mpnn_id": "2", "sequence": away_wy_seq},
            {"mpnn_id": "3", "sequence": dirty_cys_seq},
            {"mpnn_id": "4", "sequence": pocket_ok_seq},
        ],
        pocket_resids=pocket_rids,
    )
    assert [r["mpnn_id"] for r in filtered] == ["4"]
    assert any(p in pocket_rids for p in filtered[0]["pocket_wy_resids"])


def test_track4c_w11_53_metrics_and_candidate_scoring(tmp_path: Path) -> None:
    # Real folded scaffolds satisfy W11-53 composition gates
    for sid, meta in t4c.TRACK4C_SCAFFOLDS.items():
        cx = structure.load_structure(
            meta["cif_path"], target_chain="A", binder_chain="B", glycan_chain_ids=t4c.A3G3F_CHAINS
        )
        seq = "".join(t4c.AA3_TO_1.get(str(r).upper(), "X") for r in cx.binder.resnames)
        m = t4c.compute_w11_53_metrics(seq)
        assert m["hygiene_000"] == "0/0/0", sid
        assert m["w11_53_seq_pass"] is True, (sid, m)

    # Negative W11-53 sequence controls
    bad_cys = t4c.compute_w11_53_metrics("ALVKLLQDWERNCQKL" * 6)
    assert bad_cys["hygiene_ok"] is False and bad_cys["w11_53_seq_pass"] is False
    bad_pro = t4c.compute_w11_53_metrics("ALVKLLQDWERNPQKL" * 6)
    assert bad_pro["hygiene_ok"] is False and bad_pro["w11_53_seq_pass"] is False
    bad_sequon = t4c.compute_w11_53_metrics("ALVKLLQDWERNATKL" * 6)
    assert bad_sequon["hygiene_ok"] is False and bad_sequon["w11_53_seq_pass"] is False
    bad_stge = t4c.compute_w11_53_metrics(("SSSSLLLLAAAA" * 8) + "SSSSSS")
    assert bad_stge["stge_pct"] > 30.0
    assert bad_stge["stge_ok"] is False
    assert bad_stge["w11_53_seq_pass"] is False
    bad_hyd = t4c.compute_w11_53_metrics("DDDDKKKKRRRRQQQQLA" * 5)
    assert bad_hyd["hyd_core_pct"] < 25.0
    assert bad_hyd["hyd_core_ok"] is False
    assert bad_hyd["w11_53_seq_pass"] is False

    # Structure-level scoring on real CIFs + FullBareStericMap
    smap = structure.load_full_bare_steric_map(
        FULL_BARE_CIF, s4_range=(549, 614), exclude_ranges=((549, 726),)
    )

    def stub_polar(_bg_p: Path, _b_p: Path, _g_p: Path) -> dict[str, dict[str, float]]:
        return {
            "bg": {"hbond_sc": -12.0, "hbond_bb_sc": -3.0, "fa_elec": -6.0, "fa_rep": 12.0, "fa_atr": -20.0, "fa_sol": 5.0, "total_score": -40.0},
            "b": {"hbond_sc": -8.0, "hbond_bb_sc": -2.0, "fa_elec": -4.0, "fa_rep": 7.0, "fa_atr": -15.0, "fa_sol": 3.0, "total_score": -30.0},
            "g": {"hbond_sc": -1.5, "hbond_bb_sc": 0.0, "fa_elec": -1.0, "fa_rep": 3.0, "fa_atr": -2.0, "fa_sol": 1.0, "total_score": -5.0},
        }

    a2_score = t4c.score_track4c_candidate(
        t4c.TRACK4C_SCAFFOLDS["a2_step26"]["cif_path"],
        full_bare_map=smap,
        scorer_fn=stub_polar,
        rosetta_ok=True,
    )
    assert a2_score["ch_pi_trp_tyr"] >= 1
    assert a2_score["ch_pi_ok"] is True
    assert a2_score["full_bare_clash_3A"] == 0
    assert a2_score["full_bare_ok"] is True
    assert a2_score["w11_53_seq_pass"] is True
    assert a2_score["delta_e_polar_gly"] == -4.5

    # bb001 natural lacks CH-pi Trp/Tyr stacking -> strictly rejected on ch_pi gate
    bb_score = t4c.score_track4c_candidate(
        t4c.TRACK4C_SCAFFOLDS["t4b_a2_step26_unanchored_bb001_nat"]["cif_path"],
        full_bare_map=smap,
        scorer_fn=stub_polar,
        rosetta_ok=True,
    )
    assert bb_score["ch_pi_trp_tyr"] == 0
    assert bb_score["ch_pi_ok"] is False
    assert bb_score["hard_pass"] is False

    # Construct an explicit low-BUNS (<= 1), W11-53-clean, CH-pi >= 1 structure test via a2_step26 +
    # ensure full `hard_pass` gating rejects high STGE sequences even if grafted into a PDB
    cx_a2 = structure.load_structure(
        t4c.TRACK4C_SCAFFOLDS["a2_step26"]["cif_path"],
        target_chain="A",
        binder_chain="B",
        glycan_chain_ids=t4c.A3G3F_CHAINS,
    )
    a2_len = cx_a2.binder.n_res
    hi_stge_seq = ("S" * 42) + ("L" * 34) + ("A" * (a2_len - 76))
    bad_pdb = t4c._thread_sequence_on_complex_pdb(cx_a2, hi_stge_seq, tmp_path / "hi_stge.pdb")
    bad_score = t4c.score_track4c_candidate(bad_pdb, full_bare_map=smap, rosetta_ok=True)
    assert bad_score["stge_ok"] is False
    assert bad_score["hard_pass"] is False


def test_track4c_two_stage_colab_bundle_cut_scar_and_pipeline(tmp_path: Path) -> None:
    cx_a2 = structure.load_structure(
        t4c.TRACK4C_SCAFFOLDS["a2_step26"]["cif_path"],
        target_chain="A",
        binder_chain="B",
        glycan_chain_ids=t4c.A3G3F_CHAINS,
    )
    a2_seq = "".join(t4c.AA3_TO_1.get(str(r).upper(), "X") for r in cx_a2.binder.resnames)
    assert len(a2_seq) == 126

    # Cut-scar rejection on raw 549..632 FASTA
    with pytest.raises(ValueError):
        t4c.emit_two_stage_colab_l4_bundle(
            [{"design_id": "a2_test", "sequence": a2_seq}],
            out_dir=tmp_path / "bad_bundle",
            s4s5_fasta=S4S5_RAW_CUTSCAR_FASTA,
            s4s5_msa_json=S4S5_8SER_MSA_JSON,
            full_bare_cif=FULL_BARE_CIF,
        )

    bundle = t4c.emit_two_stage_colab_l4_bundle(
        [{"design_id": "a2_test", "sequence": a2_seq}],
        out_dir=tmp_path / "good_bundle",
        s4s5_fasta=S4S5_8SER_FASTA,
        s4s5_msa_json=S4S5_8SER_MSA_JSON,
        full_bare_cif=FULL_BARE_CIF,
        seed=101,
    )
    s1_dir = Path(bundle["stage1_dir"])
    s2_dir = Path(bundle["stage2_dir"])
    assert s1_dir == tmp_path / "good_bundle/colab_l4_stage1_apo_hd"
    assert s2_dir == tmp_path / "good_bundle/colab_l4_stage2_s4s5"
    assert bundle["n_stage1_jsons"] == 2
    assert bundle["n_stage2_jsons"] == 2
    assert bundle["cut_scar_preflight"]["checked"] is True
    assert [j["tokens"] for j in bundle["stage1_jobs"]] == [126, 252]
    assert [j["tokens"] for j in bundle["stage2_jobs"]] == [450, 304]
    assert all(j["tokens"] <= t4c.STAGE1_MAX_TOKENS for j in bundle["stage1_jobs"])
    assert all(j["tokens"] <= t4c.STAGE2_MAX_TOKENS for j in bundle["stage2_jobs"])
    assert len(list(s1_dir.iterdir())) == 2
    assert len(list(s2_dir.iterdir())) == 2

    # End-to-end CPU-only pipeline smoke run (`--skip-rosetta`, no LigandMPNN)
    run_dir = tmp_path / "run_t4c"
    args = argparse.Namespace(
        dry_check=False,
        run=True,
        out_dir=run_dir,
        apo_glycan_dir=t4c.DEFAULT_APO_GLYCAN_DIR,
        s4s5_fasta=S4S5_8SER_FASTA,
        s4s5_msa_json=S4S5_8SER_MSA_JSON,
        full_bare_cif=FULL_BARE_CIF,
        run_ligandmpnn=False,
        skip_rosetta=True,
        mpnn_samples=4,
        rosetta_workers=2,
        mpnn_py=t4c.t4b.DEFAULT_MPNN_PY,
        mpnn_dir=t4c.t4b.DEFAULT_MPNN_DIR,
        lig_ckpt=t4c.t4b.DEFAULT_LIG_MPNN_CKPT,
        sc_ckpt=t4c.t4b.DEFAULT_SC_MPNN_CKPT,
        rosetta_scripts_bin=t4c.t4b.DEFAULT_ROSETTA_SCRIPTS_BIN,
        rosetta_score_bin=t4c.t4b.DEFAULT_ROSETTA_SCORE_BIN,
        rosetta_db=t4c.t4b.DEFAULT_ROSETTA_DB,
        gpu_lock=tmp_path / "gpu_t4c.lock",
        seed=101,
        force=False,
    )
    dry = t4c.run_dry_check(args)
    assert dry["status"] == "WAVE13_TRACK4C_CHPI_HBNET_DRY_CHECK_PASS"

    summary = t4c.run_pipeline(args)
    assert summary["status"] == "WAVE13_TRACK4C_CHPI_HBNET_DONE"
    assert summary["n_designs_evaluated"] >= 6
    assert (run_dir / ".done_wave13_track4c").exists()
    assert (run_dir / "track4c_summary.json").exists()
    assert summary["bundle"]["n_stage1_jsons"] >= 2
    assert summary["bundle"]["n_stage2_jsons"] >= 2

    # Checkpoint resume returns stored summary cleanly
    resumed = t4c.run_pipeline(args)
    assert resumed["completed_utc"] == summary["completed_utc"]
