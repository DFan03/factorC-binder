from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
HALL_DIR = Path(__file__).resolve().parents[2] / "scripts" / "hallucination"
for _p in (str(SCRIPTS_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audit_mg3_hydrophobic_core as hc  # noqa: E402
from af3_hall import structure  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402


def _make_synthetic_chain(
    *,
    chain_id: str = "B",
    n_term_seq: str,
    c_term_seq: str,
    packed: bool,
) -> structure.ChainAtoms:
    """Build a synthetic ChainAtoms with 44-aa S3-S6 motif and N/C designed regions."""
    seq = n_term_seq + mg3v2.GAL3_V2_WT_C173S_SEQ + c_term_seq
    n_res = len(seq)
    s36_start = len(n_term_seq)
    s36_end = s36_start + mg3v2.GAL3_V2_LEN

    xyz_list: list[list[float]] = []
    atom_names: list[str] = []
    atom_res: list[int] = []
    elements: list[str] = []
    resnames: list[str] = []
    resids: list[int] = []

    for i, aa in enumerate(seq):
        resnames.append(mg3v2.AA1_TO_3[aa])
        resids.append(i + 1)
        if s36_start <= i < s36_end:
            # S3-S6 beta sheet sitting near z = 0 plane
            row = (i - s36_start) // 11
            col = (i - s36_start) % 11
            base = np.array([col * 3.2, row * 4.5, 0.0], dtype=np.float64)
            side = np.array([0.0, 0.0, 2.2], dtype=np.float64)
        else:
            if packed:
                # Helices packed closely against S3-S6 at z = 3.2 A
                idx = i if i < s36_start else (i - s36_end + len(n_term_seq))
                row = idx // 11
                col = idx % 11
                base = np.array([col * 3.2, row * 4.5, 3.2], dtype=np.float64)
                side = np.array([0.0, 0.0, -1.6], dtype=np.float64)
            else:
                # Detached / floppy loop 35 A away
                base = np.array([i * 3.8, 40.0, 40.0], dtype=np.float64)
                side = np.array([0.0, 2.0, 0.0], dtype=np.float64)

        pts = [
            ("N", "N", base + np.array([-0.8, 0.0, 0.0])),
            ("CA", "C", base),
            ("C", "C", base + np.array([0.8, 0.0, 0.0])),
            ("CB", "C", base + side),
            ("CG", "C", base + 1.3 * side),
        ]
        for aname, elem, pt in pts:
            atom_names.append(aname)
            elements.append(elem)
            xyz_list.append(pt.tolist())
            atom_res.append(i)

    return structure.ChainAtoms(
        chain_id=chain_id,
        resnames=resnames,
        resids=resids,
        atom_names=atom_names,
        elements=elements,
        xyz=np.asarray(xyz_list, dtype=np.float64),
        atom_res=np.asarray(atom_res, dtype=np.int64),
    )


def test_measure_chain_hydrophobic_core_packed_vs_unfolded(monkeypatch) -> None:
    n_seq = "VILAFILLVMLAFILMVAFIL"  # 21 aa
    c_seq = "VILAFILLVMLAFILMVAFILMVIL"  # 25 aa -> total 90 aa
    ch_packed = _make_synthetic_chain(n_term_seq=n_seq, c_term_seq=c_seq, packed=True)
    ch_floppy = _make_synthetic_chain(n_term_seq=n_seq, c_term_seq=c_seq, packed=False)

    def fake_ss(ch: structure.ChainAtoms) -> list[str]:
        # Mark designed N/C residues as 'H' for packed, 'L' for floppy
        out: list[str] = []
        s36_lo = len(n_seq)
        s36_hi = s36_lo + mg3v2.GAL3_V2_LEN
        is_packed = float(np.max(ch.xyz[:, 2])) < 10.0
        for i in range(ch.n_res):
            if s36_lo <= i < s36_hi:
                out.append("E")
            else:
                out.append("H" if is_packed else "L")
        return out

    monkeypatch.setattr(mg3v2, "_assign_residue_ss", fake_ss)

    m_ok = hc.measure_chain_hydrophobic_core(ch_packed, s36_span_1based="22..65")
    assert m_ok["n_buried_hydrophobic"] >= 10
    assert m_ok["helix_to_sheet_contacts_45A"] >= 40
    assert m_ok["helix_frac"] >= 0.35

    m_bad = hc.measure_chain_hydrophobic_core(ch_floppy, s36_span_1based="22..65")
    assert m_bad["n_buried_hydrophobic"] < 10
    assert m_bad["helix_to_sheet_contacts_45A"] == 0
    assert m_bad["helix_frac"] == 0.0


def test_audit_stage1b_row_gates_and_apo_plddt(monkeypatch, tmp_path: Path) -> None:
    n_seq = "VILAFILLVMLAFILMVAFIL"
    c_seq = "VILAFILLVMLAFILMVAFILMVIL"
    chains = {
        cid: _make_synthetic_chain(chain_id=cid, n_term_seq=n_seq, c_term_seq=c_seq, packed=True)
        for cid in ("B", "C", "D")
    }
    fake_cx = SimpleNamespace(all_chains=chains)
    monkeypatch.setattr(structure, "load_structure", lambda *a, **kw: fake_cx)
    monkeypatch.setattr(
        mg3v2,
        "_assign_residue_ss",
        lambda ch: [
            "E" if len(n_seq) <= i < len(n_seq) + mg3v2.GAL3_V2_LEN else "H"
            for i in range(ch.n_res)
        ],
    )

    cif_dummy = tmp_path / "model.cif"
    cif_dummy.write_text("# dummy\n", encoding="utf-8")
    row = {
        "wave": "work_div",
        "cand_id": "cand_good",
        "seed": "101",
        "s36_span_1based": "22..65",
        "gal_iptm_mean": "0.65",
        "local_gal_head_rmsd_mean_A": "1.30",
        "scored_cif": str(cif_dummy),
    }

    res_pass = hc.audit_stage1b_row(
        row, apo_lookup={"work_div:cand_good": {"apo_pLDDT": 89.5, "apo_cif": ""}}
    )
    assert res_pass["hydrophobic_core_pass"] is True
    assert res_pass["reject_reasons"] == ""
    assert res_pass["pse_filename"] == "mg3v2_stage1b_holo3x_cand_good_s101.pse"

    res_low_plddt = hc.audit_stage1b_row(
        row, apo_lookup={"work_div:cand_good": {"apo_pLDDT": 82.0, "apo_cif": ""}}
    )
    assert res_low_plddt["hydrophobic_core_pass"] is False
    assert "apo_pLDDT=82.00<85.0" in res_low_plddt["reject_reasons"]
    assert res_low_plddt["pse_filename"] == ""


def test_run_audit_writes_tsv_and_filters_passers(monkeypatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    for rel in [
        "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_summary.tsv",
        "glyco_binders/runs/mini_gal3_div_75_120/colab_rfd4_stage1/stage1b_holo3x_summary.tsv",
        "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/stage1b_holo3x_summary.tsv",
        "glyco_binders/runs/mini_gal3_div_75_120/stage1a_apo_summary.tsv",
        "glyco_binders/runs/mini_gal3_div_75_120/colab_rfd4_stage1/stage1a_apo_summary.tsv",
        "glyco_binders/runs/mini_gal3_v2_pilot/stage1_monomer/stage1_apo_scored.tsv",
    ]:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("cand_id\tstage1b_pass\n", encoding="utf-8")

    cif_p = tmp_path / "c.cif"
    cif_p.write_text("# dummy\n", encoding="utf-8")
    with (repo / "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_summary.tsv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["cand_id", "seed", "stage1b_pass", "s36_span_1based", "scored_cif"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow({"cand_id": "c_pass", "seed": "101", "stage1b_pass": "True", "s36_span_1based": "22..65", "scored_cif": str(cif_p)})
        w.writerow({"cand_id": "c_fail", "seed": "101", "stage1b_pass": "True", "s36_span_1based": "22..65", "scored_cif": str(cif_p)})
        w.writerow({"cand_id": "c_skip", "seed": "101", "stage1b_pass": "False", "s36_span_1based": "22..65", "scored_cif": str(cif_p)})

    with (repo / "glyco_binders/runs/mini_gal3_div_75_120/stage1a_apo_summary.tsv").open(
        "w", newline="", encoding="utf-8"
    ) as fh:
        w = csv.DictWriter(fh, fieldnames=["cand_id", "apo_pLDDT", "apo_cif"], delimiter="\t")
        w.writeheader()
        w.writerow({"cand_id": "c_pass", "apo_pLDDT": "90.0", "apo_cif": ""})
        w.writerow({"cand_id": "c_fail", "apo_pLDDT": "81.0", "apo_cif": ""})

    n_seq = "VILAFILLVMLAFILMVAFIL"
    c_seq = "VILAFILLVMLAFILMVAFILMVIL"
    chains = {
        cid: _make_synthetic_chain(chain_id=cid, n_term_seq=n_seq, c_term_seq=c_seq, packed=True)
        for cid in ("B", "C", "D")
    }
    monkeypatch.setattr(structure, "load_structure", lambda *a, **kw: SimpleNamespace(all_chains=chains))
    monkeypatch.setattr(
        mg3v2,
        "_assign_residue_ss",
        lambda ch: [
            "E" if len(n_seq) <= i < len(n_seq) + mg3v2.GAL3_V2_LEN else "H"
            for i in range(ch.n_res)
        ],
    )

    out_dir = tmp_path / "out"
    res = hc.run_audit(repo_root=repo, out_dir=out_dir, render_pse=False)
    assert res["n_inspected"] == 2
    assert res["n_pass"] == 1
    assert res["n_fail"] == 1
    assert (out_dir / "hydrophobic_core_audit.tsv").exists()
