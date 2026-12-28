#!/usr/bin/env python3
"""Stage-2 Wave 4 (N624-G01) Direct 215-aa arm2 Polish (Track 4A) + Balanced RFD4 Beam (Track 4B).

Zero RFD3, zero BoltzGen, zero Boltz-2. Evaluates directly in 215-aa `arm2` (`n_pos=189`) throughout:
- Track 4A: `4` clean CTLD-free `215-aa arm2` holo seeds (`w2a_bb02_hybsol1_cand01`, `w3a_bal_bb03_s2_2`,
  `w3a_bal_bb03_s2_1`, `w3a_bal_bb04_s2_2`) -> 2 cycles of direct `AF3(arm2) <-> MPNN` polish
  (`4` full LigandMPNN + `4` pocket-preserved exterior SolubleMPNN per seed, automatic `N:-2.5` rescue,
  strict `0-Cys/0-Pro/0-sequon/Ala<=0.25/HydroPatch<=5/|charge|<=8`), paired `arm2` glyco+bare AF3.
- Track 4B: `30` unique-seed `RFD4` step-30 H-bond beam backbones (`sm_binder_hbond_search`, `high/midpeak`,
  balanced `1:1` hotspots: `13` Sushi4 rim : `11` stem `C,D,E`) across `3` complementary sub-arms:
  1) `a3g0f_compact` (`60-85 aa`, `9` reps), 2) `a3g0f_med` (`80-100 aa`, `9` reps),
  3) `a4g2f_balanced` (`60-100 aa`, `12` reps, `target_glycoform="A4G2F"`).
  -> `3` seqs/BB (`1` full LigandMPNN + `2` pocket-preserved SolubleMPNN) -> direct `215-aa arm2` O1 ->
  top `24` `arm2 bare` O2 -> top `4-6` `p1` polish (`AF3(arm2) <-> MPNN`).
- Combined Finalist Validation & Overath Reporting:
  Merges Track 4A (`4a_p1`, `4a_p2`) + Track 4B (`4b_c1`, `4b_p1`) -> top `10-12` diverse finalists ->
  GPU `tmol 0.2.0` (`--n-pos 189`, `expected_n_sugars=len(GLYCOFORM_TREES[gf])`), Python `SC`,
  `tmol_E_per_dSASA_x100`, `glyco_ipSAE_total` (`ipSAE_min`), Monomer AF3, `N523`/`N767` `A3G0F` decoys
  (strictly via `mc2.DECOY_SITES` + `p1._extract_subseq_from_msa`), `O4` 4-glycoform breadth in `arm2`,
  `His6` (`N_his`/`C_his` in `arm2`), `ReGlyco` (`+435` offset on `arm2`), `glyco_ring_pucker_ok`,
  and Tier-1/Tier-2 classification -> `wave4_master.tsv`.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_mc2 as mc2  # noqa: E402
import n624_glyco_phase1 as p1  # noqa: E402
import n624_glyco_physics as gp  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402

LOG = logging.getLogger("n624_glyco_wave4")

ARM2_N624_POS = w3.ARM2_N624_POS  # 189
ARM2_LEN = 215

# Default 4 clean CTLD-free 215-aa arm2 holo seeds for Track 4A
TRACK4A_SEED_SPECS: tuple[dict[str, str], ...] = (
    {
        "design_id": "w2a_bb02_hybsol1_cand01",
        "source_backbone": "w2a_bb02",
        "target_glycoform": "A3G0F",
        "arm": "track4a_seed",
        "hotspot_mode": "BALANCED_1TO1",
        "sibling_rel_path": "2026-11-24_stage2c_af3hall_arm2_direct/validation/oracle5/af3_arm2_out/w2a_bb02_hybsol1_cand01_arm2/w2a_bb02_hybsol1_cand01_arm2_model.cif",
        "glob": "*w2a_bb02_hybsol1_cand01*arm2*model.cif",
        "prefer_substr": "stage2c",
    },
    {
        "design_id": "w3a_bal_bb03_s2_2",
        "source_backbone": "w3a_bal_bb03",
        "target_glycoform": "A3G0F",
        "arm": "track4a_seed",
        "hotspot_mode": "BALANCED_1TO1",
        "rel_path": "wave3_dryrun/af3_o1_out/w3a_bal_bb03_s2_2/w3a_bal_bb03_s2_2_model.cif",
        "glob": "*w3a_bal_bb03_s2_2*model.cif",
    },
    {
        "design_id": "w3a_bal_bb03_s2_1",
        "source_backbone": "w3a_bal_bb03",
        "target_glycoform": "A3G0F",
        "arm": "track4a_seed",
        "hotspot_mode": "BALANCED_1TO1",
        "rel_path": "wave3_dryrun/af3_o1_out/w3a_bal_bb03_s2_1/w3a_bal_bb03_s2_1_model.cif",
        "glob": "*w3a_bal_bb03_s2_1*model.cif",
    },
    {
        "design_id": "w3a_bal_bb04_s2_2",
        "source_backbone": "w3a_bal_bb04",
        "target_glycoform": "A3G0F",
        "arm": "track4a_seed",
        "hotspot_mode": "BALANCED_1TO1",
        "rel_path": "wave3_dryrun/af3_o1_out/w3a_bal_bb04_s2_2/w3a_bal_bb04_s2_2_model.cif",
        "glob": "*w3a_bal_bb04_s2_2*model.cif",
    },
)

# Track 4B: 3 balanced 1:1 RFD4 beam sub-arms (ZERO RFD3!)
TRACK4B_SUBARMS: tuple[dict[str, Any], ...] = (
    {
        "sub_arm": "a3g0f_compact",
        "glycoform": "A3G0F",
        "seg_min": 60,
        "seg_max": 85,
        "cif_name": "arm2_a3g0f_compact.cif",
        "out_subdir": "rfd4_compact",
        "prefix": "w4b_cmp",
        "default_n": 9,
    },
    {
        "sub_arm": "a3g0f_med",
        "glycoform": "A3G0F",
        "seg_min": 80,
        "seg_max": 100,
        "cif_name": "arm2_a3g0f_med.cif",
        "out_subdir": "rfd4_med",
        "prefix": "w4b_med",
        "default_n": 9,
    },
    {
        "sub_arm": "a4g2f_balanced",
        "glycoform": "A4G2F",
        "seg_min": 60,
        "seg_max": 100,
        "cif_name": "arm2_a4g2f_balanced.cif",
        "out_subdir": "rfd4_a4g2f",
        "prefix": "w4b_a4g2f",
        "default_n": 12,
    },
)


# ---------------- 1. Pure Helpers ----------------
def expected_sugars_for_glycoform(glycoform: str | None) -> int:
    """Return expected monosaccharide count for `glycoform` (9 for A3G0F, 12 for A4G2F, etc.)."""
    gf = str(glycoform or "A3G0F").strip().upper()
    if gf in gb.GLYCOFORM_TREES:
        return len(gb.GLYCOFORM_TREES[gf])
    return 9


def compute_glyco_ring_pucker_ok(stereo: Mapping[str, Any]) -> int:
    """Return 1 iff Cremer-Pople chair puckers, zero O1-leak, and exact sugar count all pass."""
    return int(
        bool(stereo.get("cp_pucker_ok"))
        and bool(stereo.get("o1_leak_ok"))
        and bool(stereo.get("n_sugars_ok"))
    )


def _as_float_opt(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def _as_int_opt(val: Any) -> int | None:
    f = _as_float_opt(val)
    return int(round(f)) if f is not None else None


def _extract_chain_b_seq_from_cif(cif_path: Path) -> str:
    """Extract 1-letter sequence for binder Chain B from an mmCIF complex."""
    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    seen: dict[int, str] = {}
    for a in atoms:
        if a["chain"] == "B" and a["group"] == "ATOM":
            rn = int(a["resnum"])
            if rn not in seen and a["comp"] in w3.AA3_TO_1:
                seen[rn] = w3.AA3_TO_1[a["comp"]]
    return "".join(seen[k] for k in sorted(seen.keys()))


def _resolve_track4a_seed_cif(run: Path, spec: Mapping[str, str]) -> Path | None:
    """Locate a Track 4A clean 215-aa arm2 holo CIF under `$RUN` (or sibling `$RUN/..` stage2c run) deterministically."""
    rel = spec.get("rel_path")
    if rel:
        p = run / rel
        if p.exists():
            return p
    sib_rel = spec.get("sibling_rel_path")
    if sib_rel:
        p_sib = run.parent / sib_rel
        if p_sib.exists():
            return p_sib
    pat = spec.get("glob")
    if pat:
        search_roots = [r for r in (run,) if r.exists()]
        if run.parent.exists():
            search_roots.extend(sorted(p for p in run.parent.glob("*stage2c*") if p.is_dir()))
        matches: list[Path] = []
        for sroot in search_roots:
            matches.extend(p for p in sroot.rglob(pat) if p.is_file() and "_bare" not in p.name.lower())
        matches = sorted(set(matches))
        if matches:
            prefer = spec.get("prefer_substr", "")
            if prefer:
                pref_matches = [p for p in matches if prefer in str(p)]
                if pref_matches:
                    return pref_matches[0]
            return matches[0]
    return None


def _read_arm2_seq(run: Path) -> str:
    fa = run / "targets" / "arm2_436_650.fasta"
    lines = [ln.strip() for ln in fa.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
    seq = "".join(lines).upper()
    if len(seq) != ARM2_LEN or seq[ARM2_N624_POS - 1] != "N":
        raise ValueError(f"Expected 215-aa arm2 with N at 189 in {fa}, got len={len(seq)}")
    return seq


def _to_gb_atoms(lst: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "chain_id": a["chain"],
            "res_id": int(a["resnum"]),
            "res_name": a["comp"],
            "atom_name": a["atom"],
            "element": a["elem"],
            "coord": tuple(float(x) for x in a["xyz"]),
        }
        for a in lst
    ]


def _write_clean_complex_pdb_w4(
    cif_path: Path,
    out_pdb: Path,
    *,
    expected_target_len: int = ARM2_LEN,
    s4_crop_pdb: Path | None = None,
) -> tuple[str, int]:
    """Delegate to `p1._write_clean_complex_pdb_with_sugars`, with a pure-Python mmCIF fallback if Biotite is absent."""
    try:
        return p1._write_clean_complex_pdb_with_sugars(
            cif_path, out_pdb, expected_target_len=expected_target_len, s4_crop_pdb=s4_crop_pdb
        )
    except ModuleNotFoundError:
        pass

    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for a in atoms:
        by_chain.setdefault(a["chain"], []).append(a)

    prot_chains: list[tuple[str, int, str, list[list[dict[str, Any]]]]] = []
    sugar_chains: list[list[list[dict[str, Any]]]] = []
    for ch, clist in by_chain.items():
        res_groups: dict[int, list[dict[str, Any]]] = {}
        for a in clist:
            res_groups.setdefault(int(a["resnum"]), []).append(a)
        ordered_res = [res_groups[k] for k in sorted(res_groups.keys())]
        res_names = [grp[0]["comp"] for grp in ordered_res]
        if all(rn in w3.AA3_TO_1 for rn in res_names) and len(res_names) >= 20:
            seq = "".join(w3.AA3_TO_1[rn] for rn in res_names)
            prot_chains.append((ch, len(res_names), seq, ordered_res))
        elif any(rn in gb.SUGAR_CCDS for rn in res_names):
            sugar_chains.append(ordered_res)

    if len(prot_chains) < 2:
        raise ValueError(f"{cif_path}: expected >=2 protein chains, found {len(prot_chains)}")
    prot_chains.sort(key=lambda x: abs(x[1] - expected_target_len))
    _, tgt_len, _, tgt_res = prot_chains[0]
    _, bnd_len, bnd_seq, bnd_res = prot_chains[1]

    def _emit_pdb(t_res_list: Sequence[Sequence[dict[str, Any]]], b_res_list: Sequence[Sequence[dict[str, Any]]]) -> str:
        lines: list[str] = []
        serial = 0

        def _emit_chain(r_list: Sequence[Sequence[dict[str, Any]]], ch_id: str, is_het: bool) -> None:
            nonlocal serial
            rec = "HETATM" if is_het else "ATOM  "
            for r_idx, grp in enumerate(r_list, 1):
                for a in grp:
                    serial += 1
                    an = str(a["atom"]).strip()
                    afmt = f" {an:<3s}" if len(an) < 4 else an[:4]
                    rn = str(a["comp"]).strip()[:3]
                    el = (str(a["elem"]).strip() or an[0])[:2]
                    x, y, z = a["xyz"]
                    lines.append(
                        f"{rec}{serial % 100000:5d} {afmt} {rn:>3s} {ch_id}{r_idx:4d}    "
                        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00 30.00          {el:>2s}"
                    )

        _emit_chain(t_res_list, "A", False)
        _emit_chain(b_res_list, "B", False)
        for s_idx, s_res in enumerate(sugar_chains):
            _emit_chain(s_res, chr(ord("C") + s_idx), True)
        lines.append("END")
        return "\n".join(lines) + "\n"

    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(_emit_pdb(tgt_res, bnd_res), encoding="utf-8")
    if s4_crop_pdb is not None:
        s4_crop_pdb.parent.mkdir(parents=True, exist_ok=True)
        t_sub = tgt_res[w3.ARM2_S4_LO - 1 : w3.ARM2_S4_HI] if tgt_len == ARM2_LEN else tgt_res
        s4_crop_pdb.write_text(_emit_pdb(t_sub, bnd_res), encoding="utf-8")
    return bnd_seq, bnd_len


def _write_arm2_reglyco_pdbs_w4(designs: Sequence[Mapping[str, Any]], o1_dir: Path, rg_dir: Path) -> int:
    """Delegate to `w3._write_arm2_reglyco_pdbs`, with a pure-Python mmCIF fallback if Biotite is absent."""
    try:
        return w3._write_arm2_reglyco_pdbs(designs, o1_dir, rg_dir)
    except ModuleNotFoundError:
        pass

    rg_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for r in designs:
        did = str(r["design_id"])
        res = gb.resolve_af3_run_files(o1_dir, did, bare=False)
        if res is None:
            continue
        atoms = w3.parse_mmcif_heavy_atoms(res[2])
        lines: list[str] = []
        serial = 0
        for ch, offset in (("A", w3.ARM2_OFFSET), ("B", 0)):
            sub = [a for a in atoms if a["chain"] == ch and a["group"] == "ATOM"]
            res_map: dict[int, list[dict[str, Any]]] = {}
            for a in sub:
                res_map.setdefault(int(a["resnum"]), []).append(a)
            for r_i, rk in enumerate(sorted(res_map.keys()), 1):
                for a in res_map[rk]:
                    serial += 1
                    an = str(a["atom"]).strip()
                    an_f = f" {an:<3s}" if len(an) < 4 else an[:4]
                    rn = str(a["comp"]).strip()[:3]
                    el = (str(a["elem"]).strip().upper() or an[0])[:2]
                    x, y, z = a["xyz"]
                    lines.append(
                        f"ATOM  {serial:5d} {an_f} {rn:>3s} {ch}{r_i + offset:4d}    "
                        f"{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}  1.00 50.00          {el:>2s}"
                    )
            lines.append("TER")
        lines.append("END")
        (rg_dir / f"{did}.pdb").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    return written


# ---------------- 2. Direct 215-aa arm2 Scoring (A3G0F + A4G2F + glyco_ring_pucker_ok) ----------------
def score_arm2_complex_w4(
    sum_json: Path,
    conf_json: Path,
    cif_path: Path,
    *,
    design_s4_pdb: Path | None = None,
    bare: bool = False,
    glycoform: str = "A3G0F",
) -> dict[str, Any]:
    """Score a 215-aa `arm2` AF3 complex (`n_pos=189`) with glycoform-aware sugar count and `glyco_ring_pucker_ok`."""
    sdata = json.loads(sum_json.read_text(encoding="utf-8"))
    cdata = json.loads(conf_json.read_text(encoding="utf-8"))
    iptms = gb.extract_af3_chain_iptms(sdata, bare=bare)

    tok_ch = cdata.get("token_chain_ids") or []
    pae = cdata.get("pae")
    t_idx = [i for i, c in enumerate(tok_ch) if c == "A"]
    b_idx = [i for i, c in enumerate(tok_ch) if c == "B"]
    g_idx = [i for i, c in enumerate(tok_ch) if c not in ("A", "B")]
    ips = gb.compute_ipsae_from_pae(pae, b_idx, t_idx, g_idx) if (pae is not None and b_idx and t_idx) else {
        "glyco_ipSAE_total": 0.0, "glyco_ipSAE_glycan": 0.0,
    }

    atoms = w3.parse_mmcif_heavy_atoms(cif_path)
    a_prot = [a for a in atoms if a["chain"] == "A" and a["group"] == "ATOM"]
    b_prot = [a for a in atoms if a["chain"] == "B" and a["group"] == "ATOM"]
    gly = [a for a in atoms if a["chain"] not in ("A", "B")]

    s4_atoms = [a for a in a_prot if w3.ARM2_S4_LO <= a["resnum"] <= w3.ARM2_S4_HI]
    neck_xyz = np.array([a["xyz"] for a in a_prot if w3.ARM2_NECK_LO <= a["resnum"] <= w3.ARM2_NECK_HI], dtype=np.float64)
    ctld_xyz = np.array([a["xyz"] for a in a_prot if a["resnum"] <= w3.ARM2_CTLD_HI], dtype=np.float64)
    b_xyz = np.array([a["xyz"] for a in b_prot], dtype=np.float64)

    if bare:
        s4_xyz = np.array([a["xyz"] for a in s4_atoms], dtype=np.float64)
        return {
            "arm2_bare_ipTM": iptms["glyco_ipTM"],
            "arm2_bare_ipSAE": ips["glyco_ipSAE_total"],
            "bare_nc45": w3._pair_contact_count(s4_xyz, b_xyz, cutoff=4.5),
        }

    exp_n_sug = expected_sugars_for_glycoform(glycoform)
    gm = gb.compute_glycan_interface_metrics(_to_gb_atoms(s4_atoms), _to_gb_atoms(gly), _to_gb_atoms(b_prot))
    stereo = gb.check_glycan_stereochemistry(
        _to_gb_atoms(atoms), asn_res_id=ARM2_N624_POS, expected_n_sugars=exp_n_sug
    )

    # Sushi4-aligned core RMSD (aligning predicted arm2 139..201 CA -> design Sushi4 CA)
    s4_rmsd = float("nan")
    if design_s4_pdb is not None and design_s4_pdb.exists():
        try:
            d_arr = gp.load_structure_any(design_s4_pdb)
            d_arr = d_arr[(d_arr.element != "H") & (~d_arr.hetero)]
            d_a_ca = d_arr[(d_arr.chain_id == "A") & (d_arr.atom_name == "CA")]
            if len(d_a_ca) == ARM2_LEN:
                d_s4_ca = d_a_ca[(d_a_ca.res_id >= w3.ARM2_S4_LO) & (d_a_ca.res_id <= w3.ARM2_S4_HI)].coord
            else:
                d_s4_ca = d_a_ca.coord
            d_b_ca = d_arr[(d_arr.chain_id == "B") & (d_arr.atom_name == "CA")].coord

            p_s4_ca = np.array(
                [a["xyz"] for a in sorted([x for x in s4_atoms if x["atom"] == "CA"], key=lambda x: x["resnum"])],
                dtype=np.float64,
            )
            p_b_ca = np.array(
                [a["xyz"] for a in sorted([x for x in b_prot if x["atom"] == "CA"], key=lambda x: x["resnum"])],
                dtype=np.float64,
            )
            if len(p_s4_ca) == 63 and len(d_s4_ca) == 63 and len(p_b_ca) == len(d_b_ca) and len(p_b_ca) >= 3:
                R_al, t_al, _ = w3.kabsch_align(p_s4_ca, np.asarray(d_s4_ca, dtype=np.float64))
                p_b_al = p_b_ca @ R_al + t_al
                s4_rmsd = float(np.sqrt(np.mean(np.sum((p_b_al - np.asarray(d_b_ca, dtype=np.float64)) ** 2, axis=1))))
        except Exception:
            s4_rmsd = float("nan")

    ctld_c = w3._pair_contact_count(b_xyz, ctld_xyz, cutoff=4.5)
    return {
        "glyco_stereo_ok": int(stereo["glyco_stereo_ok"]),
        "glyco_ring_pucker_ok": compute_glyco_ring_pucker_ok(stereo),
        "arm2_glyco_ipTM": iptms["glyco_ipTM"],
        "glyco_binder_vs_target_iptm": iptms["glyco_binder_vs_target_iptm"],
        "glyco_binder_vs_glycan_iptm": iptms["glyco_binder_vs_glycan_iptm"],
        "glyco_ipSAE_total": ips["glyco_ipSAE_total"],
        "glyco_ipSAE_glycan": ips["glyco_ipSAE_glycan"],
        "sushi4_aligned_core_rmsd": round(s4_rmsd, 4) if math.isfinite(s4_rmsd) else "",
        "glycan_contacts_45": gm["glycan_contacts_45"],
        "n_sugars_contacted": gm["n_sugars_contacted"],
        "glycan_hbonds_35": gm["glycan_hbonds_35"],
        "ch_pi_contacts": gm["ch_pi_contacts"],
        "unsat_buried_stem_polars": gm["unsat_buried_stem_polars"],
        "glycan_delta_rasa": round(float(gm["glycan_delta_rasa"]), 3),
        "sushi4_rim_residues": gm["sushi4_rim_residues"],
        "sushi4_rim_atoms": gm["sushi4_rim_atoms"],
        "arm2_neck_contacts": w3._pair_contact_count(b_xyz, neck_xyz, cutoff=4.5),
        "arm2_ctld_contacts": ctld_c,
        "intact_clash_ok": int(ctld_c == 0),
    }


def cmd_wave4_score_arm2(args: argparse.Namespace) -> int:
    """Score a directory of 215-aa `arm2` AF3 outputs (`--bare` for O2), respecting per-row `target_glycoform`."""
    des_rows = gb.read_tsv(Path(args.designs_tsv))
    af3_dir = Path(args.af3_dir)
    bare = bool(args.bare)
    out_rows: list[dict[str, Any]] = []
    for r in des_rows:
        did = r["design_id"]
        gf = str(r.get("target_glycoform") or "A3G0F")
        res = gb.resolve_af3_run_files(af3_dir, did, bare=bare)
        if res is None:
            LOG.warning("wave4_score_arm2 missing AF3 output for %s (bare=%s)", did, bare)
            continue
        ds_p = Path(r["design_struct"]) if r.get("design_struct") else None
        sc = score_arm2_complex_w4(res[0], res[1], res[2], design_s4_pdb=ds_p, bare=bare, glycoform=gf)
        row = dict(r)
        row.update(sc)
        if not bare:
            row["holo_struct"] = str(res[2])
        else:
            row["bare_struct"] = str(res[2])
        out_rows.append(row)
    gb.write_tsv(Path(args.out_tsv), out_rows)
    LOG.info("wave4_score_arm2 wrote %d rows to %s (bare=%s)", len(out_rows), args.out_tsv, bare)
    return 0


# ---------------- 3. Track 4A: Clean 215-aa arm2 Holo Polish ----------------
def cmd_wave4_prep_4a_seeds(args: argparse.Namespace) -> int:
    """Build the 4-seed table from our clean 215-aa `arm2` holo CIFs on `work`."""
    run = Path(args.run)
    seeds: list[dict[str, Any]] = []
    for spec in TRACK4A_SEED_SPECS:
        cif = _resolve_track4a_seed_cif(run, spec)
        if cif is None or not cif.exists():
            LOG.warning("wave4_prep_4a_seeds: missing holo CIF for %s under %s", spec["design_id"], run)
            continue
        seq = _extract_chain_b_seq_from_cif(cif)
        if not seq:
            LOG.warning("wave4_prep_4a_seeds: could not parse Chain B sequence from %s", cif)
            continue
        seeds.append({
            "campaign_id": "N624-G01",
            "cycle": "wave4_seed",
            "arm": spec["arm"],
            "sub_arm": "track4a_seed",
            "target_glycoform": spec["target_glycoform"],
            "hotspot_mode": spec["hotspot_mode"],
            "source_backbone": spec["source_backbone"],
            "sequence_track": "seed_holo",
            "design_id": spec["design_id"],
            "binder_len": len(seq),
            "sequence": seq,
            "holo_struct": str(cif),
        })
    if not seeds:
        raise FileNotFoundError(f"wave4_prep_4a_seeds found 0 valid Track 4A seed CIFs under {run}")
    gb.write_tsv(Path(args.out_tsv), seeds)
    LOG.info("wave4_prep_4a_seeds wrote %d seeds to %s", len(seeds), args.out_tsv)
    return 0


def cmd_wave4_arm2_polish(args: argparse.Namespace) -> int:
    """Direct `AF3(arm2) <-> MPNN` polish on 215-aa `arm2` holo complexes (`expected_target_len=215`, `n_pos=189`).

    Generates `seqs_per_mode` (default 4) full `LigandMPNN` + `seqs_per_mode` (default 4) pocket-preserved
    exterior `SolubleMPNN` (`mc2.prepare_pocket_preserved_pdb` + `--fixed_residues`) with automatic `N:-2.5`
    sequon rescue and strict pre-AF3 hygiene (`0 Cys / 0 Pro / 0 sequon / Ala<=0.25 / HydroPatch<=5 / |Q|<=8`),
    then writes paired 215-aa `arm2` glyco (`n_pos=189`) + bare AF3 JSONs using cached `arm2` MSA.
    """
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = gb.read_tsv(Path(args.seeds_tsv))
    arm2_seq = _read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None

    pdbs_dir = out_dir / "seed_pdbs"
    s4_pdbs_dir = out_dir / "s4_design_pdbs"
    mpnn_full_dir = out_dir / "mpnn_full"
    mpnn_hyb_dir = out_dir / "mpnn_hyb"
    o1_in = out_dir / "af3_glyco_in"
    o2_in = out_dir / "af3_bare_in"
    o1_in.mkdir(parents=True, exist_ok=True)
    o2_in.mkdir(parents=True, exist_ok=True)

    seqs_per_mode = int(args.seqs_per_mode)
    n_samples = int(args.n_samples)
    temperature = float(args.temperature)
    polished: list[dict[str, Any]] = []

    for srow in seed_rows:
        sid = str(srow["design_id"])
        gf = str(srow.get("target_glycoform") or "A3G0F").upper()
        arm = str(srow.get("arm") or "track4a")
        sub_arm = str(srow.get("sub_arm") or arm)
        hmode = str(srow.get("hotspot_mode") or "BALANCED_1TO1")
        src_bb = str(srow.get("source_backbone") or sid)
        holo_path = Path(str(srow.get("holo_struct") or ""))
        if not holo_path.exists():
            LOG.warning("wave4_arm2_polish skipping %s: missing holo_struct %s", sid, holo_path)
            continue

        seed_pdb = pdbs_dir / f"{sid}.pdb"
        s4_seed_pdb = s4_pdbs_dir / f"{sid}.pdb"
        native_seq, bnd_len = _write_clean_complex_pdb_w4(
            holo_path, seed_pdb, expected_target_len=ARM2_LEN, s4_crop_pdb=s4_seed_pdb
        )
        all_b = list(range(1, bnd_len + 1))
        pocket = mc2.pocket_res_1based_from_pdb(seed_pdb, cutoff=6.0)
        exterior = [i for i in all_b if i not in pocket]
        seen: set[str] = {native_seq}

        # Mode 1: Full-sequence LigandMPNN (`--ligand_mpnn_use_atom_context 1`, `--pack_side_chains 1`, N:-2.5 rescue)
        full_kept = mc2._run_mpnn_with_sequon_rescue(
            seed_pdb,
            all_b,
            mpnn_full_dir / sid,
            bnd_len=bnd_len,
            seen=seen,
            target_n=seqs_per_mode,
            model_type="ligand_mpnn",
            checkpoint=mc2.LIG_MPNN_WT,
            n_samples=n_samples,
            temperature=temperature,
            pack_side_chains=True,
        )
        for idx_f, (seq, v, _, mpnn_mode) in enumerate(full_kept, 1):
            did = f"{sid}_{args.tag}_lmpnn{idx_f}"
            polished.append({
                "campaign_id": "N624-G01",
                "cycle": args.tag,
                "arm": arm,
                "sub_arm": sub_arm,
                "target_glycoform": gf,
                "hotspot_mode": hmode,
                "source_backbone": src_bb,
                "parent_seed": sid,
                "sequence_track": "ligandmpnn",
                "design_id": did,
                "binder_len": bnd_len,
                "sequence": seq,
                "cys_cnt": v["cys_cnt"],
                "pro_cnt": v["pro_cnt"],
                "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0,
                "design_struct": str(s4_seed_pdb if s4_seed_pdb.exists() else seed_pdb),
                "complex_pdb": str(seed_pdb),
                "track": args.track,
                "mpnn_mode": mpnn_mode,
                "max_hydropatch": v["max_hydropatch"],
                "n_pocket_fixed": len(pocket),
            })

        # Mode 2: Pocket-preserved exterior SolubleMPNN (locks <=6.0 A arm2 contact pocket while stabilizing core)
        if exterior:
            hyb_pdb = mpnn_hyb_dir / f"{sid}_pocket_preserved.pdb"
            mc2.prepare_pocket_preserved_pdb(seed_pdb, hyb_pdb, pocket_res_1based=pocket)
            hyb_kept = mc2._run_mpnn_with_sequon_rescue(
                hyb_pdb,
                exterior,
                mpnn_hyb_dir / sid,
                bnd_len=bnd_len,
                seen=seen,
                target_n=seqs_per_mode,
                model_type="soluble_mpnn",
                checkpoint=mc2.SOL_MPNN_WT,
                fixed_res_1based=sorted(pocket),
                n_samples=n_samples,
                temperature=temperature,
            )
            for idx_h, (seq, v, _, mpnn_mode) in enumerate(hyb_kept, 1):
                did = f"{sid}_{args.tag}_hybsol{idx_h}"
                polished.append({
                    "campaign_id": "N624-G01",
                    "cycle": args.tag,
                    "arm": arm,
                    "sub_arm": sub_arm,
                    "target_glycoform": gf,
                    "hotspot_mode": hmode,
                    "source_backbone": src_bb,
                    "parent_seed": sid,
                    "sequence_track": "hybrid_solmpnn",
                    "design_id": did,
                    "binder_len": bnd_len,
                    "sequence": seq,
                    "cys_cnt": v["cys_cnt"],
                    "pro_cnt": v["pro_cnt"],
                    "sequon_cnt": v["sequon_cnt"],
                    "n_predicted_structures": 0,
                    "design_struct": str(s4_seed_pdb if s4_seed_pdb.exists() else seed_pdb),
                    "complex_pdb": str(seed_pdb),
                    "track": args.track,
                    "mpnn_mode": mpnn_mode,
                    "max_hydropatch": v["max_hydropatch"],
                    "n_pocket_fixed": len(pocket),
                })

    extra_cols = [
        "sub_arm", "hotspot_mode", "parent_seed", "design_struct", "complex_pdb",
        "track", "mpnn_mode", "max_hydropatch", "n_pocket_fixed",
    ]
    gb.write_tsv(out_dir / "polished_designs.tsv", polished, gb.LINEAGE_COLS + extra_cols)

    for r in polished:
        did = str(r["design_id"]).lower()
        gf = str(r["target_glycoform"])
        b_seq = str(r["sequence"])
        jg = gb.build_af3_glyco_json(
            name=did,
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform=gf,
            binder_seq=b_seq,
            target_msa_json=msa_opt,
            seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(jg), encoding="utf-8")
        jb = gb.build_af3_glyco_json(
            name=f"{did}_bare",
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform=None,
            binder_seq=b_seq,
            target_msa_json=msa_opt,
            seed=1,
        )
        (o2_in / f"{did}_bare.json").write_text(json.dumps(jb), encoding="utf-8")

    LOG.info(
        "wave4_arm2_polish (%s) generated %d designs from %d seeds (arm2 n_pos=%d)",
        args.tag, len(polished), len(seed_rows), ARM2_N624_POS,
    )
    return 0


def select_polish_seeds(
    o1_rows: Sequence[Mapping[str, Any]],
    o2_map: Mapping[str, Mapping[str, Any]],
    o1_dir: Path | None,
    *,
    top_k: int = 6,
    max_per_bb: int = 2,
    min_glycan_c45: int = 0,
) -> list[dict[str, Any]]:
    """Select top `top_k` diverse seeds (max `max_per_bb` per `source_backbone`) from paired `arm2` O1+O2 rows.

    Rank key: `(arm2_glyco_ipTM >= 0.25 and arm2_delta_ipTM >= 0.10 and glycan_contacts_45 >= 5,
                arm2_delta_ipTM, arm2_glyco_ipTM)` descending.
    """
    paired: list[tuple[tuple[int, float, float], dict[str, Any]]] = []
    for r1 in o1_rows:
        did = str(r1["design_id"])
        if did not in o2_map:
            continue
        r2 = o2_map[did]
        g_ip = _as_float_opt(r1.get("arm2_glyco_ipTM"))
        b_ip = _as_float_opt(r2.get("arm2_bare_ipTM"))
        if g_ip is None or b_ip is None:
            continue
        d_ip = g_ip - b_ip
        c45 = _as_int_opt(r1.get("glycan_contacts_45")) or 0
        if c45 < int(min_glycan_c45):
            continue

        holo_s = ""
        if o1_dir is not None and o1_dir.exists():
            res = gb.resolve_af3_run_files(o1_dir, did, bare=False)
            if res is not None:
                holo_s = str(res[2])
        if not holo_s:
            holo_s = str(r1.get("holo_struct") or "")

        row = dict(r1)
        row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
        row["arm2_delta_ipTM"] = f"{d_ip:.4f}"
        g_ips = _as_float_opt(r1.get("glyco_ipSAE_total"))
        b_ips = _as_float_opt(r2.get("arm2_bare_ipSAE"))
        if g_ips is not None and b_ips is not None:
            row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
            row["arm2_delta_ipSAE"] = f"{(g_ips - b_ips):.4f}"
        row["holo_struct"] = holo_s

        gate_ok = int(g_ip >= 0.25 and d_ip >= 0.10 and c45 >= 5)
        paired.append(((gate_ok, d_ip, g_ip), row))

    paired.sort(key=lambda x: (x[0], str(x[1].get("design_id", ""))), reverse=True)
    chosen: list[dict[str, Any]] = []
    bb_counts: dict[str, int] = {}
    for _, row in paired:
        if len(chosen) >= int(top_k):
            break
        bb = str(row.get("source_backbone") or row["design_id"])
        if bb_counts.get(bb, 0) >= int(max_per_bb):
            continue
        bb_counts[bb] = bb_counts.get(bb, 0) + 1
        chosen.append(row)
    return chosen


def cmd_wave4_select_polish_seeds(args: argparse.Namespace) -> int:
    """CLI wrapper selecting top `4-6` diverse seeds (max `2/BB`) for `4a_p2` or `4b_p1` polish."""
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    o2_map = {r["design_id"]: r for r in gb.read_tsv(Path(args.o2_tsv))}
    o1_dir = Path(args.o1_dir) if args.o1_dir else None
    chosen = select_polish_seeds(
        o1_rows,
        o2_map,
        o1_dir,
        top_k=int(args.top_k),
        max_per_bb=int(args.max_per_bb),
        min_glycan_c45=int(args.min_glycan_c45),
    )
    out_p = Path(args.out_tsv)
    if chosen:
        gb.write_tsv(out_p, chosen)
    else:
        hdr = list(gb.LINEAGE_COLS) + [
            "sub_arm", "hotspot_mode", "arm2_glyco_ipTM", "arm2_bare_ipTM", "arm2_delta_ipTM",
            "glycan_contacts_45", "holo_struct",
        ]
        gb.write_tsv(out_p, [], hdr)
    LOG.info(
        "wave4_select_polish_seeds selected %d/%d paired candidates (max_per_bb=%d) -> %s",
        len(chosen), len(o1_rows), int(args.max_per_bb), out_p,
    )
    return 0


# ---------------- 4. Track 4B: Balanced 1:1 RFD4 Beam (ZERO RFD3!) ----------------
def cmd_wave4_prep_4b(args: argparse.Namespace) -> int:
    """Build 3 balanced 1:1 RFD4 annotated CIFs across complementary length & glycoform sub-arms (ZERO RFD3)."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    cifs_dir = out_dir / "inputs"
    cifs_dir.mkdir(parents=True, exist_ok=True)

    a3g0f_cif = Path(args.arm2_a3g0f_cif) if args.arm2_a3g0f_cif else (
        run / "targets" / "af3_out" / "arm2_a3g0f" / "arm2_a3g0f_model.cif"
    )
    a4g2f_cif = Path(args.arm2_a4g2f_cif) if args.arm2_a4g2f_cif else (
        run / "targets" / "af3_out" / "arm2_a4g2f" / "arm2_a4g2f_model.cif"
    )
    if not a3g0f_cif.exists():
        raise FileNotFoundError(f"Missing arm2 A3G0F reference CIF: {a3g0f_cif}")

    quotas = {
        "a3g0f_compact": int(args.n_compact),
        "a3g0f_med": int(args.n_med),
        "a4g2f_balanced": int(args.n_a4g2f),
    }

    manifest: dict[str, Any] = {"rfd3_enabled": False, "sub_arms": {}}
    for cfg in TRACK4B_SUBARMS:
        sa = cfg["sub_arm"]
        gf = cfg["glycoform"]
        if gf == "A4G2F" and a4g2f_cif.exists():
            in_cif = a4g2f_cif
            used_fallback = False
        else:
            in_cif = a3g0f_cif
            used_fallback = (gf == "A4G2F")
        out_cif = cifs_dir / cfg["cif_name"]
        hs = w3.build_arm3a_balanced_rfd4_cif(
            in_cif,
            out_cif,
            seg_min=int(cfg["seg_min"]),
            seg_max=int(cfg["seg_max"]),
        )
        manifest["sub_arms"][sa] = {
            "target_glycoform": gf,
            "in_cif": str(in_cif),
            "used_a3g0f_fallback": used_fallback,
            "out_cif": str(out_cif),
            "seg_min": int(cfg["seg_min"]),
            "seg_max": int(cfg["seg_max"]),
            "n_replicates": quotas[sa],
            "n_rim": hs["n_rim"],
            "n_sugar": hs["n_sugar"],
            "ratio": hs["ratio"],
            "n_hot_annotated": hs.get("n_hot_annotated", hs["n_rim"] + hs["n_sugar"]),
        }

    (out_dir / "prep_4b_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOG.info("wave4_prep_4b wrote 3 balanced 1:1 RFD4 CIFs (ZERO RFD3) under %s", cifs_dir)
    return 0


def cmd_wave4_seq_design_4b(args: argparse.Namespace) -> int:
    """Discover up to 30 unique-seed RFD4 beam BBs (9+9+12), run 1 full LigandMPNN + 2 pocket-preserved SolMPNN, prep arm2 O1."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    arm2_seq = _read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None

    quotas = {
        "a3g0f_compact": int(args.n_compact),
        "a3g0f_med": int(args.n_med),
        "a4g2f_balanced": int(args.n_a4g2f),
    }

    backbones: list[tuple[str, str, str, Path]] = []
    for cfg in TRACK4B_SUBARMS:
        sa = cfg["sub_arm"]
        gf = cfg["glycoform"]
        q = quotas[sa]
        sdir = out_dir / cfg["out_subdir"] / "out" / "inference_samples"
        if sdir.exists() and q > 0:
            raw_cifs = sorted(sdir.rglob("*_generated.cif"))
            picked = mc2.dedup_rfd4_beam_cifs_by_rep(raw_cifs, quota=q)
            for idx, cif in enumerate(picked, 1):
                backbones.append((sa, gf, f"{cfg['prefix']}_bb{idx:02d}", cif))

    pdbs_dir = out_dir / "complex_pdbs"
    s4_pdbs_dir = out_dir / "s4_design_pdbs"
    mpnn_dir = out_dir / "mpnn"
    o1_in = out_dir / "af3_o1_in"
    o1_in.mkdir(parents=True, exist_ok=True)

    n_full = int(args.n_full_mpnn)
    n_sol = int(args.n_sol_mpnn)
    design_rows: list[dict[str, Any]] = []

    for sub_arm, gf, bb_id, cif_path in backbones:
        pdb_path = pdbs_dir / f"{bb_id}.pdb"
        s4_pdb_path = s4_pdbs_dir / f"{bb_id}.pdb"
        try:
            native_seq, bnd_len = _write_clean_complex_pdb_w4(
                cif_path, pdb_path, expected_target_len=ARM2_LEN, s4_crop_pdb=s4_pdb_path
            )
        except Exception as exc:
            LOG.warning("wave4_seq_design_4b skip %s (%s): %s", bb_id, cif_path.name, exc)
            continue

        rc_diag = w3.compute_rigid_arm2_clash_diagnostics(pdb_path)
        all_b = list(range(1, bnd_len + 1))
        seen: set[str] = set()

        def _append_row(did: str, seq_track: str, seq: str, v: Mapping[str, Any], mpnn_mode: str) -> None:
            design_rows.append({
                "campaign_id": "N624-G01",
                "cycle": "wave4_4b_c1",
                "arm": "track4b_rfd4",
                "sub_arm": sub_arm,
                "target_glycoform": gf,
                "hotspot_mode": "BALANCED_1TO1",
                "source_backbone": bb_id,
                "sequence_track": seq_track,
                "design_id": did,
                "binder_len": bnd_len,
                "sequence": seq,
                "cys_cnt": v["cys_cnt"],
                "pro_cnt": v["pro_cnt"],
                "sequon_cnt": v["sequon_cnt"],
                "n_predicted_structures": 0,
                "design_struct": str(s4_pdb_path if s4_pdb_path.exists() else pdb_path),
                "complex_pdb": str(pdb_path),
                "track": "track4b_c1",
                "mpnn_mode": mpnn_mode,
                "max_hydropatch": v["max_hydropatch"],
                "rigid_neck_hv25": rc_diag["rigid_neck_hv25"],
                "rigid_ctld_hv25": rc_diag["rigid_ctld_hv25"],
                "rigid_clash_ok": rc_diag["rigid_clash_ok"],
            })

        # 1 full LigandMPNN (n_samples=32, T=0.15, pack_side_chains=True, automatic N:-2.5 rescue)
        s1_res = mc2._run_mpnn_with_sequon_rescue(
            pdb_path,
            all_b,
            mpnn_dir / "full" / bb_id,
            bnd_len=bnd_len,
            seen=seen,
            target_n=n_full,
            model_type="ligand_mpnn",
            checkpoint=mc2.LIG_MPNN_WT,
            n_samples=32,
            temperature=0.15,
            pack_side_chains=True,
        )
        s1_seq: str | None = None
        s1_packed: Path | None = None
        for idx_s1, (seq, v, packed_p, mmode) in enumerate(s1_res, 1):
            if s1_seq is None:
                s1_seq = seq
                s1_packed = packed_p
            _append_row(f"{bb_id}_s1_{idx_s1}", "ligandmpnn", seq, v, mmode)

        # 2 pocket-preserved exterior SolubleMPNN
        src_s2 = s1_packed if s1_packed is not None else pdb_path
        pocket = mc2.pocket_res_1based_from_pdb(src_s2, cutoff=6.0)
        exterior = [i for i in all_b if i not in pocket]
        if exterior:
            s2_pdb = mpnn_dir / "sol" / f"{bb_id}_pocket_preserved.pdb"
            mc2.prepare_pocket_preserved_pdb(src_s2, s2_pdb, pocket_res_1based=pocket, new_seq=s1_seq)
            s2_res = mc2._run_mpnn_with_sequon_rescue(
                s2_pdb,
                exterior,
                mpnn_dir / "sol" / bb_id,
                bnd_len=bnd_len,
                seen=seen,
                target_n=n_sol,
                model_type="soluble_mpnn",
                checkpoint=mc2.SOL_MPNN_WT,
                fixed_res_1based=sorted(pocket),
                n_samples=32,
                temperature=0.15,
            )
            for idx_s2, (seq, v, _, mmode) in enumerate(s2_res, 1):
                _append_row(f"{bb_id}_s2_{idx_s2}", "hybrid_solmpnn", seq, v, mmode)

    extra_cols = [
        "sub_arm", "hotspot_mode", "design_struct", "complex_pdb", "track",
        "mpnn_mode", "max_hydropatch", "rigid_neck_hv25", "rigid_ctld_hv25", "rigid_clash_ok",
    ]
    gb.write_tsv(out_dir / "designs_4b.tsv", design_rows, gb.LINEAGE_COLS + extra_cols)

    # Prep direct 215-aa arm2 O1 AF3 JSONs matching each sub-arm's target_glycoform (A3G0F / A4G2F)
    for row in design_rows:
        did = str(row["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=did,
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform=str(row["target_glycoform"]),
            binder_seq=str(row["sequence"]),
            target_msa_json=msa_opt,
            seed=1,
        )
        (o1_in / f"{did}.json").write_text(json.dumps(j), encoding="utf-8")

    n_bbs = len({r["source_backbone"] for r in design_rows})
    LOG.info(
        "wave4_seq_design_4b wrote %d designs from %d/%d RFD4 BBs (arm2 n_pos=%d)",
        len(design_rows), n_bbs, len(backbones), ARM2_N624_POS,
    )
    return 0


def cmd_wave4_prep_4b_o2(args: argparse.Namespace) -> int:
    """Select top `total_k` (default 24, >= `min_per_subarm` per sub-arm) from Track 4B O1 and prep arm2 bare O2 JSONs."""
    run = Path(args.run)
    arm2_seq = _read_arm2_seq(run)
    o1_rows = gb.read_tsv(Path(args.o1_tsv))
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None
    total_k = int(args.total_k)
    min_per_subarm = int(args.min_per_subarm)

    def _rank_key(r: Mapping[str, Any]) -> tuple[float, float]:
        g = _as_float_opt(r.get("arm2_glyco_ipTM")) or 0.0
        c45 = _as_int_opt(r.get("glycan_contacts_45")) or 0
        ips = _as_float_opt(r.get("glyco_ipSAE_total")) or 0.0
        return (g + (0.05 if c45 >= 5 else 0.0), ips)

    by_sa: dict[str, list[dict[str, str]]] = {}
    for r in o1_rows:
        by_sa.setdefault(r.get("sub_arm") or r.get("arm") or "unknown", []).append(r)

    chosen: list[dict[str, str]] = []
    chosen_ids: set[str] = set()
    for sa_rows in by_sa.values():
        sa_rows.sort(key=_rank_key, reverse=True)
        for r in sa_rows[:min_per_subarm]:
            if len(chosen) < total_k:
                chosen.append(r)
                chosen_ids.add(r["design_id"])

    rest = [r for r in o1_rows if r["design_id"] not in chosen_ids]
    rest.sort(key=_rank_key, reverse=True)
    for r in rest:
        if len(chosen) >= total_k:
            break
        chosen.append(r)
        chosen_ids.add(r["design_id"])

    chosen.sort(key=_rank_key, reverse=True)
    gb.write_tsv(Path(args.out_tsv), chosen)

    o2_in = Path(args.o2_in_dir)
    o2_in.mkdir(parents=True, exist_ok=True)
    for r in chosen:
        did = str(r["design_id"]).lower()
        j = gb.build_af3_glyco_json(
            name=f"{did}_bare",
            target_seq=arm2_seq,
            target_n624_1based=ARM2_N624_POS,
            glycoform=None,
            binder_seq=str(r["sequence"]),
            target_msa_json=msa_opt,
            seed=1,
        )
        (o2_in / f"{did}_bare.json").write_text(json.dumps(j), encoding="utf-8")

    LOG.info("wave4_prep_4b_o2 selected %d designs into %s", len(chosen), o2_in)
    return 0


# ---------------- 5. Combined Finalist Validation & Overath Reporting ----------------
def _link_af3_run_dir(src_af3_root: Path, dst_af3_root: Path, did: str, *, bare: bool) -> bool:
    """Link or copy a single AF3 output directory into a unified finalist root for `mc2_tmol_relax_score`."""
    res = gb.resolve_af3_run_files(src_af3_root, did, bare=bare)
    if res is None:
        return False
    src_dir = res[2].parent
    dst_af3_root.mkdir(parents=True, exist_ok=True)
    dst_dir = dst_af3_root / src_dir.name
    if dst_dir.exists() or dst_dir.is_symlink():
        if dst_dir.is_symlink() or dst_dir.is_file():
            dst_dir.unlink()
        else:
            shutil.rmtree(dst_dir)
    try:
        os.symlink(src_dir.resolve(), dst_dir, target_is_directory=True)
    except OSError:
        shutil.copytree(src_dir, dst_dir)
    return True


def cmd_wave4_prep_final(args: argparse.Namespace) -> int:
    """Merge Track 4A (p1/p2) + Track 4B (c1/p1), pick top `10-12` diverse finalists, and prep all validation inputs."""
    run = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm2_seq = _read_arm2_seq(run)
    msa_json = Path(args.msa_json)
    msa_opt = msa_json if msa_json.exists() else None
    top_k = int(args.top_k)
    max_per_bb = int(args.max_per_bb)

    merged_by_id: dict[str, dict[str, Any]] = {}
    for spec in args.source:
        parts = spec.split(":", 4)
        if len(parts) != 5:
            raise ValueError(f"Expected --source label:o1_tsv:o2_tsv:o1_dir:o2_dir, got {spec!r}")
        label, o1_tsv_s, o2_tsv_s, o1_dir_s, o2_dir_s = parts
        o1_tsv = Path(o1_tsv_s)
        o2_tsv = Path(o2_tsv_s)
        if not o1_tsv.exists() or not o2_tsv.exists():
            LOG.info("wave4_prep_final skipping absent source %s", label)
            continue
        o1_rows = gb.read_tsv(o1_tsv)
        o2_map = {r["design_id"]: r for r in gb.read_tsv(o2_tsv)}
        for r1 in o1_rows:
            did = str(r1["design_id"])
            if did not in o2_map:
                continue
            r2 = o2_map[did]
            g_ip = _as_float_opt(r1.get("arm2_glyco_ipTM"))
            b_ip = _as_float_opt(r2.get("arm2_bare_ipTM"))
            if g_ip is None or b_ip is None:
                continue
            d_ip = g_ip - b_ip
            g_ips = _as_float_opt(r1.get("glyco_ipSAE_total"))
            b_ips = _as_float_opt(r2.get("arm2_bare_ipSAE"))

            row: dict[str, Any] = dict(r1)
            row["source_stage"] = label
            row["o1_dir"] = o1_dir_s
            row["o2_dir"] = o2_dir_s
            row["arm2_bare_ipTM"] = f"{b_ip:.4f}"
            row["arm2_delta_ipTM"] = f"{d_ip:.4f}"
            if g_ips is not None and b_ips is not None:
                row["arm2_bare_ipSAE"] = f"{b_ips:.4f}"
                row["arm2_delta_ipSAE"] = f"{(g_ips - b_ips):.4f}"
            row["bare_nc45"] = r2.get("bare_nc45", "")
            merged_by_id[did] = row

    all_paired = list(merged_by_id.values())

    def _final_rank(r: Mapping[str, Any]) -> tuple[int, float, float, int]:
        g_ip = _as_float_opt(r.get("arm2_glyco_ipTM")) or 0.0
        d_ip = _as_float_opt(r.get("arm2_delta_ipTM")) or -9.0
        c45 = _as_int_opt(r.get("glycan_contacts_45")) or 0
        return (int(c45 >= 4), d_ip, g_ip, c45)

    all_paired.sort(key=lambda r: (_final_rank(r), str(r["design_id"])), reverse=True)
    gb.write_tsv(out_dir / "all_paired_candidates.tsv", all_paired)

    # Enforce per-backbone diversity cap
    finalists: list[dict[str, Any]] = []
    bb_counts: dict[str, int] = {}
    for row in all_paired:
        if len(finalists) >= top_k:
            break
        bb = str(row.get("source_backbone") or row["design_id"])
        if bb_counts.get(bb, 0) >= max_per_bb:
            continue
        bb_counts[bb] = bb_counts.get(bb, 0) + 1
        finalists.append(row)

    gb.write_tsv(out_dir / "final_candidates.tsv", finalists)

    # Create unified symlink roots so mc2_tmol_relax_score & ReGlyco work across multi-stage finalists
    o1_links = out_dir / "final_o1_af3"
    o2_links = out_dir / "final_o2_af3"
    o1_links.mkdir(parents=True, exist_ok=True)
    o2_links.mkdir(parents=True, exist_ok=True)

    mono_in = out_dir / "af3_mono_in"
    decoy_in = out_dir / "af3_decoy_in"
    o4_in = out_dir / "af3_o4_breadth_in"
    histag_in = out_dir / "af3_histag_in"
    for d in (mono_in, decoy_in, o4_in, histag_in):
        d.mkdir(parents=True, exist_ok=True)

    # Decoy windows STRICTLY via mc2.DECOY_SITES + p1._extract_subseq_from_msa!
    decoy_seqs: dict[str, tuple[str, int]] = {}
    if msa_json.exists():
        for dtag, (lo, hi, n_uniprot) in mc2.DECOY_SITES.items():
            d_seq = p1._extract_subseq_from_msa(msa_json, lo, hi)
            d_npos = n_uniprot - lo + 1
            if 1 <= d_npos <= len(d_seq) and d_seq[d_npos - 1] == "N":
                decoy_seqs[dtag] = (d_seq, d_npos)
            else:
                LOG.warning("Decoy %s residue at %d not N; skipping", dtag, d_npos)

    n_o1_linked = 0
    n_o2_linked = 0
    n_o4 = 0
    n_ht = 0
    n_dec = 0
    for r in finalists:
        did = str(r["design_id"])
        did_lo = did.lower()
        gf = str(r.get("target_glycoform") or "A3G0F").upper()
        b_seq = str(r["sequence"]).strip().upper()

        if r.get("o1_dir") and _link_af3_run_dir(Path(str(r["o1_dir"])), o1_links, did, bare=False):
            n_o1_linked += 1
        if r.get("o2_dir") and _link_af3_run_dir(Path(str(r["o2_dir"])), o2_links, did, bare=True):
            n_o2_linked += 1

        # 1) Monomer AF3
        jm = {
            "name": f"{did_lo}_mono",
            "modelSeeds": [1],
            "dialect": "alphafold3",
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": b_seq, "unpairedMsa": f">b\n{b_seq}\n", "pairedMsa": "", "templates": []}}],
        }
        (mono_in / f"{did_lo}_mono.json").write_text(json.dumps(jm), encoding="utf-8")

        # 2) N523 / N767 A3G0F decoys
        for dtag, (d_seq, d_npos) in decoy_seqs.items():
            jd = gb.build_af3_glyco_json(
                name=f"{did_lo}_decoy_{dtag.lower()}",
                target_seq=d_seq,
                target_n624_1based=d_npos,
                glycoform="A3G0F",
                binder_seq=b_seq,
                target_msa_json=msa_opt,
                seed=1,
            )
            (decoy_in / f"{did_lo}_decoy_{dtag.lower()}.json").write_text(json.dumps(jd), encoding="utf-8")
            n_dec += 1

        # 3) O4 4-glycoform breadth in 215-aa arm2 (n_pos=189)
        for gf_k in ("A1G0F", "A3G0F", "A4G2F", "A3G0"):
            if gf_k == gf:
                continue
            jname = f"{did_lo}__{gf_k.lower()}"
            jo4 = gb.build_af3_glyco_json(
                name=jname,
                target_seq=arm2_seq,
                target_n624_1based=ARM2_N624_POS,
                glycoform=gf_k,
                binder_seq=b_seq,
                target_msa_json=msa_opt,
                seed=1,
            )
            (o4_in / f"{jname}.json").write_text(json.dumps(jo4), encoding="utf-8")
            n_o4 += 1

        # 4) His6 (N_his, C_his) in 215-aa arm2 (n_pos=189)
        ht = mc2.build_histag_variants(b_seq)
        for tname, info in ht.items():
            if info["seq_ok"]:
                jht = gb.build_af3_glyco_json(
                    name=f"{did_lo}_{tname.lower()}",
                    target_seq=arm2_seq,
                    target_n624_1based=ARM2_N624_POS,
                    glycoform=gf,
                    binder_seq=str(info["sequence"]),
                    target_msa_json=msa_opt,
                    seed=1,
                )
                (histag_in / f"{did_lo}_{tname.lower()}.json").write_text(json.dumps(jht), encoding="utf-8")
                n_ht += 1

    # 5) ReGlyco PDBs (+435 offset on arm2 so Asn189 -> A:624)
    n_rg = _write_arm2_reglyco_pdbs_w4(finalists, o1_links, out_dir / "reglyco_pdbs")
    LOG.info(
        "wave4_prep_final: %d paired -> %d finalists (o1_links=%d, o2_links=%d, decoys=%d, o4=%d, histag=%d, reglyco=%d)",
        len(all_paired), len(finalists), n_o1_linked, n_o2_linked, n_dec, n_o4, n_ht, n_rg,
    )
    return 0


def evaluate_wave4_tier(row: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Tier-1 / Tier-2 classification on direct 215-aa `arm2` Wave 4 metrics."""
    g_ip = _as_float_opt(row.get("arm2_glyco_ipTM"))
    b_ip = _as_float_opt(row.get("arm2_bare_ipTM"))
    d_ip = _as_float_opt(row.get("arm2_delta_ipTM"))
    if d_ip is None and g_ip is not None and b_ip is not None:
        d_ip = g_ip - b_ip
    d_ips = _as_float_opt(row.get("arm2_delta_ipSAE"))
    c45 = _as_int_opt(row.get("glycan_contacts_45"))
    ctld_c = _as_int_opt(row.get("arm2_ctld_contacts"))
    intact_ok = _as_int_opt(row.get("intact_clash_ok"))
    if intact_ok is None and ctld_c is not None:
        intact_ok = int(ctld_c == 0)

    eval_row: dict[str, Any] = dict(row)
    eval_row["glyco_ipTM"] = g_ip
    eval_row["bare_ipTM"] = b_ip
    eval_row["delta_ipTM"] = d_ip
    eval_row["delta_ipSAE"] = d_ips
    eval_row["glyco_core_rmsd"] = _as_float_opt(row.get("sushi4_aligned_core_rmsd"))
    eval_row["arm2_glycan_contacts"] = c45
    eval_row["intact_clash_ok"] = intact_ok

    gates = gb.evaluate_glyco_gates(eval_row)

    # Require both off-target decoys tested before granting Tier-1 or Tier-2 (no untested false positives!)
    d_n523 = _as_float_opt(row.get("decoy_n523_iptm"))
    d_n767 = _as_float_opt(row.get("decoy_n767_iptm"))
    extra_o5_fail: list[str] = []
    if d_n523 is None:
        extra_o5_fail.append("decoy_n523_untested")
    if d_n767 is None:
        extra_o5_fail.append("decoy_n767_untested")

    o5_reasons = list(gates["oracle5_reasons"]) + extra_o5_fail
    t2_o5_reasons = list(gates["oracle5_tier2_reasons"]) + extra_o5_fail
    o5_pass = int(len(o5_reasons) == 0)
    o5_t2_pass = int(len(t2_o5_reasons) == 0)
    t1 = int(gates["oracle1_pass"] and gates["oracle2_pass"] and gates["oracle3_pass"] and o5_pass)
    t2 = int(gates["oracle1_tier2_pass"] and gates["oracle2_tier2_pass"] and gates["oracle3_pass"] and o5_t2_pass)
    tier = "tier1" if t1 else ("tier2" if t2 else "fail")

    fail_reasons = list(gates["oracle1_reasons"]) + list(gates["oracle2_reasons"]) + o5_reasons
    return {
        "oracle1_pass": gates["oracle1_pass"],
        "oracle2_pass": gates["oracle2_pass"],
        "oracle5_pass": o5_pass,
        "tier1_pass": t1,
        "tier2_pass": t2,
        "tier": tier,
        "fail_reasons": ";".join(fail_reasons),
    }


def cmd_wave4_report(args: argparse.Namespace) -> int:
    """Aggregate all Wave 4 finalists & paired candidates with Overath metrics, `glyco_ring_pucker_ok`, and Tier-1/2."""
    final_dir = Path(args.final_dir)
    all_tsv = Path(args.all_paired_tsv) if args.all_paired_tsv else (final_dir / "all_paired_candidates.tsv")
    fin_tsv = Path(args.final_tsv) if args.final_tsv else (final_dir / "final_candidates.tsv")
    rel_tsv = Path(args.relax_tsv) if args.relax_tsv else (final_dir / "tmol_scored.tsv")

    fin_rows = gb.read_tsv(fin_tsv) if fin_tsv.exists() else []
    fin_ids = {r["design_id"] for r in fin_rows}
    base_rows = gb.read_tsv(all_tsv) if all_tsv.exists() else list(fin_rows)
    rel_map = {r["design_id"]: r for r in gb.read_tsv(rel_tsv)} if rel_tsv.exists() else {}

    o1_links = final_dir / "final_o1_af3"
    rel_dir = final_dir / "tmol_relaxed"
    mono_dir = final_dir / "af3_mono_out"
    decoy_dir = final_dir / "af3_decoy_out"
    o4_dir = final_dir / "af3_o4_breadth_out"
    ht_dir = final_dir / "af3_histag_out"

    # ReGlyco outer-arm clash scores
    rg_map: dict[str, tuple[float, float]] = {}
    rg_tsv = final_dir / "reglyco_out" / "scores.tsv"
    if rg_tsv.exists():
        by_c: dict[str, list[dict[str, str]]] = {}
        for r in gb.read_tsv(rg_tsv):
            by_c.setdefault(r["complex"], []).append(r)
        for did, grp in by_c.items():
            rg_map[did] = (
                max(float(x.get("v2_frac17") or 0.0) for x in grp),
                min(float(x.get("v2_median_mind") or 0.0) for x in grp),
            )

    # O4 4-glycoform breadth AF3 outputs (in arm2)
    o4_map: dict[str, dict[str, float]] = {}
    if o4_dir.exists():
        for sp in o4_dir.rglob("*_summary_confidences.json"):
            stem = sp.parent.name
            if "__" in stem:
                did_lo, gf_lo = stem.rsplit("__", 1)
                o4_map.setdefault(did_lo, {})[gf_lo.upper()] = gb.extract_af3_chain_iptms(
                    json.loads(sp.read_text(encoding="utf-8")), bare=False
                )["glyco_ipTM"]

    master: list[dict[str, Any]] = []
    for r in base_rows:
        did = str(r["design_id"])
        did_lo = did.lower()
        gf = str(r.get("target_glycoform") or "A3G0F").upper()
        row: dict[str, Any] = dict(r)
        row["is_finalist"] = int(did in fin_ids)

        g_ip = _as_float_opt(r.get("arm2_glyco_ipTM")) or 0.0
        b_ip = _as_float_opt(r.get("arm2_bare_ipTM"))
        d_ip = _as_float_opt(r.get("arm2_delta_ipTM"))
        if d_ip is None and b_ip is not None:
            d_ip = g_ip - b_ip
            row["arm2_delta_ipTM"] = f"{d_ip:.4f}"
        g_c45 = _as_int_opt(r.get("glycan_contacts_45")) or 0
        ctld_c = _as_int_opt(r.get("arm2_ctld_contacts"))
        if row.get("intact_clash_ok") in ("", None) and ctld_c is not None:
            row["intact_clash_ok"] = int(ctld_c == 0)

        # GPU tmol 0.2.0 + Python SC + Overath physics
        rel = rel_map.get(did, {})
        for col in (
            "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
            "biotite_dSASA", "tmol_E_per_dSASA_x100", "post_relax_stereo_ok",
        ):
            row[col] = rel.get(col, "")
        if rel.get("post_relax_stereo_ok") not in ("", None):
            row["glyco_stereo_ok"] = int(float(rel["post_relax_stereo_ok"]))

        # Post-relax glyco_ring_pucker_ok on tmol_relaxed/{did}_glyco_relaxed.cif if present
        row["post_relax_ring_pucker_ok"] = ""
        rel_cif = rel_dir / f"{did}_glyco_relaxed.cif"
        if rel_cif.exists():
            try:
                rel_atoms = _to_gb_atoms(w3.parse_mmcif_heavy_atoms(rel_cif))
                st_rel = gb.check_glycan_stereochemistry(
                    rel_atoms, asn_res_id=ARM2_N624_POS, expected_n_sugars=expected_sugars_for_glycoform(gf)
                )
                row["post_relax_ring_pucker_ok"] = compute_glyco_ring_pucker_ok(st_rel)
                row["glyco_ring_pucker_ok"] = row["post_relax_ring_pucker_ok"]
            except Exception as exc:
                LOG.warning("wave4_report post-relax pucker check failed for %s: %s", did, exc)

        # Monomer AF3
        row["mono_plddt"] = ""
        row["mono_rmsd"] = ""
        m_res = gb.resolve_af3_run_files(mono_dir, f"{did_lo}_mono", bare=False) if mono_dir.exists() else None
        if m_res is not None:
            mc = json.loads(m_res[1].read_text(encoding="utf-8"))
            pl = [float(x) for x in (mc.get("atom_plddts") or [])]
            if pl:
                row["mono_plddt"] = f"{sum(pl) / len(pl):.2f}"
            o1_res = gb.resolve_af3_run_files(o1_links, did, bare=False) if o1_links.exists() else None
            if o1_res is None and r.get("o1_dir"):
                o1_res = gb.resolve_af3_run_files(Path(str(r["o1_dir"])), did, bare=False)
            if o1_res is not None:
                m_atoms = w3.parse_mmcif_heavy_atoms(m_res[2])
                h_atoms = w3.parse_mmcif_heavy_atoms(o1_res[2])
                m_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in m_atoms if x["chain"] == "A" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                h_ca = np.array(
                    [a["xyz"] for a in sorted([x for x in h_atoms if x["chain"] == "B" and x["atom"] == "CA"], key=lambda x: x["resnum"])],
                    dtype=np.float64,
                )
                if len(m_ca) >= 3 and len(m_ca) == len(h_ca):
                    _, _, m_rmsd = w3.kabsch_align(m_ca, h_ca)
                    row["mono_rmsd"] = f"{m_rmsd:.3f}"

        # Off-target N523 / N767 A3G0F decoys
        for dtag in ("n523", "n767"):
            d_res = gb.resolve_af3_run_files(decoy_dir, f"{did_lo}_decoy_{dtag}", bare=False) if decoy_dir.exists() else None
            if d_res is not None:
                ds = json.loads(d_res[0].read_text(encoding="utf-8"))
                val = gb.extract_af3_chain_iptms(ds, bare=False)["glyco_ipTM"]
                row[f"decoy_{dtag}_iptm"] = f"{val:.4f}"
            else:
                row[f"decoy_{dtag}_iptm"] = ""

        # O4 4-glycoform breadth in arm2
        o4d = dict(o4_map.get(did_lo, {}))
        if did in fin_ids or o4d:
            o4d[gf] = g_ip
        for gf_k in ("A1G0F", "A3G0F", "A4G2F", "A3G0"):
            row[f"o4_{gf_k.lower()}_iptm"] = f"{o4d[gf_k]:.4f}" if gf_k in o4d else ""
        b_val = b_ip if b_ip is not None else 9.0
        passing_forms = [
            gf_k for gf_k, val in o4d.items()
            if val >= 0.60 and (val - b_val >= 0.20 or b_val <= 0.45)
        ]
        row["breadth_class"] = gb.classify_breadth(passing_forms) if o4d else ""

        # His6 tag checks (N_his, C_his in arm2)
        seq = str(r.get("sequence") or "")
        row["histag_n_iptm"] = ""
        row["histag_c_iptm"] = ""
        row["histag_seq_ok"] = ""
        row["histag_pass"] = ""
        if seq:
            ht_vars = mc2.build_histag_variants(seq)
            ht_seq_ok = int(any(v["seq_ok"] for v in ht_vars.values()))
            row["histag_seq_ok"] = ht_seq_ok
            if ht_dir.exists():
                ht_vals: list[float] = []
                for ttag, col_k in (("n_his", "histag_n_iptm"), ("c_his", "histag_c_iptm")):
                    h_res = gb.resolve_af3_run_files(ht_dir, f"{did_lo}_{ttag}", bare=False)
                    if h_res is not None:
                        hv = gb.extract_af3_chain_iptms(json.loads(h_res[0].read_text(encoding="utf-8")), bare=False)["glyco_ipTM"]
                        row[col_k] = f"{hv:.4f}"
                        ht_vals.append(hv)
                if ht_vals:
                    row["histag_pass"] = int(max(ht_vals) >= 0.45 and bool(ht_seq_ok))

        # ReGlyco (+435 offset on arm2, un-inverted)
        if did in rg_map:
            f17, mm = rg_map[did]
            row["reglyco_v2_frac17"] = f"{f17:.4f}"
            row["reglyco_v2_median_mind"] = f"{mm:.4f}"
            row["reglyco_pass"] = gb.evaluate_reglyco_glycan_binder(f17, g_c45, max_frac17=0.30, min_contacts=8)
        else:
            row["reglyco_v2_frac17"] = ""
            row["reglyco_v2_median_mind"] = ""
            row["reglyco_pass"] = ""

        # Tier-1 / Tier-2 classification
        row.update(evaluate_wave4_tier(row))
        master.append(row)

    master.sort(
        key=lambda x: (
            int(x.get("tier1_pass") or 0),
            int(x.get("tier2_pass") or 0),
            int(x.get("is_finalist") or 0),
            _as_float_opt(x.get("arm2_delta_ipTM")) if _as_float_opt(x.get("arm2_delta_ipTM")) is not None else -9.0,
            _as_float_opt(x.get("arm2_glyco_ipTM")) or 0.0,
        ),
        reverse=True,
    )

    preferred_cols = [
        "campaign_id", "track", "source_stage", "arm", "sub_arm", "target_glycoform",
        "source_backbone", "sequence_track", "design_id", "binder_len", "is_finalist",
        "tier", "tier1_pass", "tier2_pass", "oracle1_pass", "oracle2_pass", "oracle5_pass",
        "arm2_glyco_ipTM", "arm2_bare_ipTM", "arm2_delta_ipTM",
        "glyco_binder_vs_target_iptm", "glyco_binder_vs_glycan_iptm",
        "glyco_ipSAE_total", "glyco_ipSAE_glycan", "arm2_bare_ipSAE", "arm2_delta_ipSAE",
        "sushi4_aligned_core_rmsd",
        "sc_python", "tmol_E_int_glyco", "tmol_E_int_bare", "delta_e_tmol",
        "biotite_dSASA", "tmol_E_per_dSASA_x100",
        "glyco_stereo_ok", "glyco_ring_pucker_ok", "post_relax_stereo_ok", "post_relax_ring_pucker_ok",
        "glycan_contacts_45", "n_sugars_contacted", "glycan_hbonds_35", "ch_pi_contacts",
        "unsat_buried_stem_polars", "glycan_delta_rasa", "sushi4_rim_residues", "sushi4_rim_atoms",
        "arm2_neck_contacts", "arm2_ctld_contacts", "intact_clash_ok",
        "mono_plddt", "mono_rmsd", "decoy_n523_iptm", "decoy_n767_iptm",
        "o4_a1g0f_iptm", "o4_a3g0f_iptm", "o4_a4g2f_iptm", "o4_a3g0_iptm", "breadth_class",
        "histag_n_iptm", "histag_c_iptm", "histag_seq_ok", "histag_pass",
        "reglyco_v2_frac17", "reglyco_v2_median_mind", "reglyco_pass",
        "cys_cnt", "pro_cnt", "sequon_cnt", "mpnn_mode", "max_hydropatch",
        "fail_reasons", "sequence",
    ]
    extra = [k for row in master for k in row if k not in preferred_cols and k not in ("o1_dir", "o2_dir")]
    all_cols = list(dict.fromkeys(preferred_cols + extra))
    gb.write_tsv(Path(args.out_tsv), master, all_cols)
    n_t1 = sum(int(x["tier1_pass"]) for x in master)
    n_t2 = sum(int(x["tier2_pass"]) for x in master)
    LOG.info(
        "wave4_report wrote %d rows to %s (finalists=%d, tier1=%d, tier2=%d)",
        len(master), args.out_tsv, len(fin_ids), n_t1, n_t2,
    )
    return 0


# ---------------- 6. CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_4a = sub.add_parser("wave4_prep_4a_seeds")
    p_4a.add_argument("--run", required=True)
    p_4a.add_argument("--out-tsv", required=True)
    p_4a.set_defaults(func=cmd_wave4_prep_4a_seeds)

    p_pol = sub.add_parser("wave4_arm2_polish")
    p_pol.add_argument("--run", required=True)
    p_pol.add_argument("--seeds-tsv", required=True)
    p_pol.add_argument("--out-dir", required=True)
    p_pol.add_argument("--tag", default="p1")
    p_pol.add_argument("--track", default="track4a_p1")
    p_pol.add_argument("--seqs-per-mode", type=int, default=4)
    p_pol.add_argument("--n-samples", type=int, default=32)
    p_pol.add_argument("--temperature", type=float, default=0.15)
    p_pol.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_pol.set_defaults(func=cmd_wave4_arm2_polish)

    p_sel = sub.add_parser("wave4_select_polish_seeds")
    p_sel.add_argument("--o1-tsv", required=True)
    p_sel.add_argument("--o2-tsv", required=True)
    p_sel.add_argument("--o1-dir", default="")
    p_sel.add_argument("--out-tsv", required=True)
    p_sel.add_argument("--top-k", type=int, default=6)
    p_sel.add_argument("--max-per-bb", type=int, default=2)
    p_sel.add_argument("--min-glycan-c45", type=int, default=0)
    p_sel.set_defaults(func=cmd_wave4_select_polish_seeds)

    p_4b = sub.add_parser("wave4_prep_4b")
    p_4b.add_argument("--run", required=True)
    p_4b.add_argument("--out-dir", required=True)
    p_4b.add_argument("--arm2-a3g0f-cif", default="")
    p_4b.add_argument("--arm2-a4g2f-cif", default="")
    p_4b.add_argument("--n-compact", type=int, default=9)
    p_4b.add_argument("--n-med", type=int, default=9)
    p_4b.add_argument("--n-a4g2f", type=int, default=12)
    p_4b.set_defaults(func=cmd_wave4_prep_4b)

    p_seq4b = sub.add_parser("wave4_seq_design_4b")
    p_seq4b.add_argument("--run", required=True)
    p_seq4b.add_argument("--out-dir", required=True)
    p_seq4b.add_argument("--n-compact", type=int, default=9)
    p_seq4b.add_argument("--n-med", type=int, default=9)
    p_seq4b.add_argument("--n-a4g2f", type=int, default=12)
    p_seq4b.add_argument("--n-full-mpnn", type=int, default=1)
    p_seq4b.add_argument("--n-sol-mpnn", type=int, default=2)
    p_seq4b.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_seq4b.set_defaults(func=cmd_wave4_seq_design_4b)

    p_o2 = sub.add_parser("wave4_prep_4b_o2")
    p_o2.add_argument("--run", required=True)
    p_o2.add_argument("--o1-tsv", required=True)
    p_o2.add_argument("--o2-in-dir", required=True)
    p_o2.add_argument("--out-tsv", required=True)
    p_o2.add_argument("--total-k", type=int, default=24)
    p_o2.add_argument("--min-per-subarm", type=int, default=6)
    p_o2.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_o2.set_defaults(func=cmd_wave4_prep_4b_o2)

    p_sc = sub.add_parser("wave4_score_arm2")
    p_sc.add_argument("--designs-tsv", required=True)
    p_sc.add_argument("--af3-dir", required=True)
    p_sc.add_argument("--bare", action="store_true")
    p_sc.add_argument("--out-tsv", required=True)
    p_sc.set_defaults(func=cmd_wave4_score_arm2)

    p_fin = sub.add_parser("wave4_prep_final")
    p_fin.add_argument("--run", required=True)
    p_fin.add_argument("--out-dir", required=True)
    p_fin.add_argument("--source", action="append", required=True, help="label:o1_tsv:o2_tsv:o1_dir:o2_dir")
    p_fin.add_argument("--top-k", type=int, default=12)
    p_fin.add_argument("--max-per-bb", type=int, default=2)
    p_fin.add_argument("--msa-json", default=p1.DEFAULT_MSA_JSON)
    p_fin.set_defaults(func=cmd_wave4_prep_final)

    p_rep = sub.add_parser("wave4_report")
    p_rep.add_argument("--final-dir", required=True)
    p_rep.add_argument("--all-paired-tsv", default="")
    p_rep.add_argument("--final-tsv", default="")
    p_rep.add_argument("--relax-tsv", default="")
    p_rep.add_argument("--out-tsv", required=True)
    p_rep.set_defaults(func=cmd_wave4_report)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [n624_glyco_wave4] %(message)s")
    logging.Formatter.converter = time.gmtime
    gb.seed_everything(args.seed)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
