#!/usr/bin/env python3
"""Wave 12 Move 3: Official AF3 Full-Target Screen for All 3 Survivor Branches (work A100-80GB).

Consumes survivors cleanly from:
  - Branch A (`comp1` Composite Mix):
      * Default curated mix (`029_rd01, 029_rd13, 029_rd15, 025_rd01, 025_rd02, 025_rd08, 025_rd09`
        from `wave12_comp1_redesign/comp1_redesign_ranked.json` + `optc_composite_029_m02` from
        `wave11_optionC_shards/comp1/raw_colab_out/optionC_worker_designs.json`), all `0/0/0`.
      * Evaluated on `apo` + `apo 2x homodimer` + intact `full994_{n624, bare}` (`18,499`-row target MSA,
        `pairedMsa=""`, `templates=[]`, binder `N_MSA=1`).
  - Branch B (Move 2 Track 3 Single-`Ca2+` `Arm M & L` AF2 Survivors):
      * Official AF3 `+CCD:CA` (`{"ligand": {"id": "O", "ccdCodes": ["CA"]}}`, zero covalent bonds to `O`)
        AND `-Ca2+` (Ca2+-dependence control!) across `full994_n624 + CA`, `full994_n624 -Ca2+`,
        `full994_bare + CA`, `apo + CA`, `apo -Ca2+`, and `apo 2x homodimer`.
      * Scores `Ca2+` coordination (`>= 4` binder `Q/D/E/N` O atoms `<= 2.9 A`, `GAL O3/O4 <= 2.9 A`,
        `0` clashes `< 2.2 A`) + `W11-32` `evaluate_glyco_stereo`.
  - Branch C (Move 2 Track 2 Compact DI `d_NC <= 12 A` `M2` Anchors Inserted into `g08_c08` AND `A2_step26`):
      * Enforces strict `d_nc_A <= 12.0`, `0/0/0` hygiene on `M2` + short rigid non-GS hinges (`2-4 aa`,
        ZERO `GS`/`SG`, e.g. `EAA`/`AQA`) + entire `A2_step26` DI construct (`0` Cys / `0` sequon on `g08_c08` DI).
      * Host 1 (`g08_c08`, `138 aa`, cut at F4-F5 loop `cut_index=120`): builds split-column chimeric A3M via
        `predictor.build_domain_insertion_msa_fields(gal3c_a3m, g08_c08_seq, 120, l1+m2+l2)` (`pairedMsa=""`, `templates=[]`).
      * Host 2 (`A2_step26`, `126 aa`, cut at opposite-face loop `cut_index=75` `K75|G76`): `N_MSA=1`, `pairedMsa=""`, `templates=[]`.
      * Evaluated on `apo` + `apo 2x homodimer` + intact `full994_{n624, bare}` with discontinuous split-domain scoring.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
DESIGN_DIR = REPO_ROOT / "scripts" / "design"
COLAB_DIR = REPO_ROOT / "scripts" / "colab"
GLYCO_SCRIPTS_DIR = REPO_ROOT / "glyco_binders" / "scripts"
for _p in (str(HALL_DIR), str(DESIGN_DIR), str(COLAB_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_wave10_batch1_fusion as b1  # noqa: E402
import n624_wave10_fusion_full994_probe as fp  # noqa: E402
import n624_wave10_m1_a as m1a  # noqa: E402
import n624_wave10_recovery_dryrun as rec  # noqa: E402
import run_wave11_phase3_final_val as fv  # noqa: E402
import run_wave12_move1_a2_di_probe as m1p  # noqa: E402
from af3_hall import predictor, proposals, structure  # noqa: E402

# Canonical host sequences & loop cut indices
A2_STEP26_SEQ = m1p.A2_STEP26_SEQ
A2_DEFAULT_CUT_0BASED = 75  # K75|G76 opposite-face exposed loop (rASA=0.75, gly=22.3 A)
G08_C08_SEQ = (
    "LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFEIENNRRVIVSNTKY"
    "DNFWGRETRQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEISKLGISGDIDLTSASYTMI"
)
G08_C08_DEFAULT_CUT_0BASED = 120  # Recommended F4-F5 loop (optionC_stageC0_manifest.json)

DEFAULT_COMP1_CURATED_IDS: tuple[str, ...] = (
    "optc_composite_029_rd01",
    "optc_composite_029_rd13",
    "optc_composite_029_rd15",
    "optc_composite_029_m02",
    "optc_composite_025_rd01",
    "optc_composite_025_rd02",
    "optc_composite_025_rd08",
    "optc_composite_025_rd09",
)
DEFAULT_DI_HINGES: tuple[str, str] = ("EAA", "AQA")
DI_D_NC_MAX_A = 12.0
DEFAULT_MAX_DI_ANCHORS = 6
CA2_LIGAND_RESNAMES: frozenset[str] = frozenset({"GLN", "ASP", "GLU", "ASN"})
CA2_COORD_MIN_A = 2.1
CA2_COORD_MAX_A = 2.9
CA2_MIN_BINDER_OXYGENS = 5
SINGLE_GLYCAN_CHAINS: tuple[str, ...] = tuple("CDEFGHIJKLMN")
DUAL_N523_CHAINS: tuple[str, ...] = tuple("CDEFGHIJKLMN")
DUAL_N624_CHAINS: tuple[str, ...] = tuple("OPQRSTUVWXYZ")
SCREEN_SEEDS: tuple[int, ...] = (101, 102)

# Pass-1 standalone M2 pre-triage on bare Sushi4-5 (mature resids 549..726, 178 aa, AF3 bkt 384)
PASS1_SUSHI45_START_1BASED = 549
PASS1_SUSHI45_END_1BASED = 726
PASS1_LOCAL_S4_RANGES: tuple[tuple[int, int], ...] = ((1, 63),)
PASS1_LOCAL_S5C_RANGES: tuple[tuple[int, int], ...] = ((64, 81), (122, 178))
PASS1_LOCAL_HINGE_RANGES: tuple[tuple[int, int], ...] = ((82, 121),)
PASS1_M2_STRICT_S4_MIN = 10
PASS1_M2_STRICT_S5C_MIN = 6
PASS1_M2_STRICT_IPTM_MIN = 0.55
PASS1_M2_STRICT_MIN_WINNERS = 3
PASS1_M2_FALLBACK_IPTM_MIN = 0.45
PASS1_M2_FALLBACK_MAX_WINNERS = 2
PASS1_M2_MAX_G08_HOSTS = 4
PASS1_M2_MAX_A2_HOSTS = 2

# Pass-2B hit-gated selectivity thresholds (applied to BOTH Branch A comp1 & Branch C DI)
PASS2B_M1_N624_C45_MIN = 10
PASS2B_N624_G_IP_MIN = 0.25

DEFAULT_MODEL_DIR = "/opt/soft/alphafold3/models"
DEFAULT_RUN_DIR = Path("<DATA_ROOT>/pd/runs/wave12_move3_af3_screen")
DEFAULT_COMP1_REDESIGN_JSON = Path("<DATA_ROOT>/pd/runs/wave12_comp1_redesign/comp1_redesign_ranked.json")
DEFAULT_COMP1_WORKER_JSON = (
    REPO_ROOT / "glyco_binders" / "results" / "wave11_optionC_shards" / "comp1" / "raw_colab_out" / "optionC_worker_designs.json"
)
DEFAULT_MOVE2_SUMMARY_JSON = Path("<DATA_ROOT>/pd/runs/wave12_move2_work_rfd4_mpnn/wave12_move2_summary.json")
DEFAULT_GAL3C_MSA_JSON = REPO_ROOT / "glyco_binders" / "inputs" / "wave11_optionC_stageC0" / "wt_gal3c_c173s_unpaired_msa.json"
DEFAULT_LOCAL_FULL_BARE_CIF = fv.DEFAULT_LOCAL_FULL_BARE_CIF


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_rigid_hinges(l1: str, l2: str) -> None:
    for lname, lk in (("L1", l1), ("L2", l2)):
        s = lk.strip().upper()
        if not (2 <= len(s) <= 4):
            raise ValueError(f"Rigid hinge {lname}={s!r} must be 2-4 aa")
        if "GS" in s or "SG" in s:
            raise ValueError(f"Rigid hinge {lname}={s!r} contains forbidden GS/SG motif")
        proposals.validate_binder_seq(s, lname, exclude_aa="CP", forbid_sequon=True)


def load_gal3c_a3m_for_g08_c08(gal3c_msa_json: Path = DEFAULT_GAL3C_MSA_JSON) -> str:
    """Load WT Gal3C C173S unpaired A3M and rewrite row-0 query sequence to exact 138-aa `g08_c08`."""
    raw = json.loads(gal3c_msa_json.read_text(encoding="utf-8"))
    a3m = str(raw.get("unpairedMsa") or "")
    recs = predictor.parse_a3m(a3m)
    if not recs:
        return f">g08_c08\n{G08_C08_SEQ}\n"
    q_hdr, q_row = recs[0]
    q_clean = "".join(c for c in q_row if not c.islower()).upper()
    if len(q_clean) != len(G08_C08_SEQ):
        raise ValueError(f"Gal3C A3M query len {len(q_clean)} != g08_c08 len {len(G08_C08_SEQ)}")
    lines = [f"{q_hdr}\n{G08_C08_SEQ}"] + [f"{hdr}\n{row}" for hdr, row in recs[1:]]
    return "\n".join(lines) + "\n"


def build_ca2_af3_json(
    *,
    name: str,
    target_seq: str | None,
    target_msa_fields: tuple[str, str, list[Any]] | None,
    binder_seq: str,
    glycan_anchors_1based: Sequence[int] = (),
    include_ca2: bool = True,
    seed: int = 101,
) -> dict[str, Any]:
    """Build official AF3 JSON for Track 3 Ca2+ binders (`+CCD:CA` non-covalent ligand chain `O` OR `-Ca2+` control)."""
    proposals.validate_binder_seq(binder_seq, name, exclude_aa="CP", forbid_sequon=True)
    b_msa = (f">B\n{binder_seq}\n", "", [])
    if target_seq is None:
        # Apo monomer (+Ca2+ or -Ca2+)
        pl: dict[str, Any] = {
            "dialect": "alphafold3",
            "version": 2,
            "name": str(name).lower(),
            "modelSeeds": [int(seed)],
            "sequences": [
                {
                    "protein": {
                        "id": "A",
                        "sequence": binder_seq,
                        "unpairedMsa": f">A\n{binder_seq}\n",
                        "pairedMsa": "",
                        "templates": [],
                    }
                }
            ],
        }
        if include_ca2:
            pl["sequences"].append({"ligand": {"id": "O", "ccdCodes": ["CA"]}})
        return pl

    assert target_msa_fields is not None
    pl = b1.build_batch1_af3_json(
        name=name,
        target_seq=target_seq,
        target_msa_fields=target_msa_fields,
        binder_seq=binder_seq,
        binder_msa_fields=b_msa,
        glycan_anchors_1based=glycan_anchors_1based,
        seed=int(seed),
    )
    if include_ca2:
        # Non-covalent Ca2+ ion (Chain O, CCD "CA"); NEVER added to bondedAtomPairs!
        used_ids = {
            (e.get("protein") or e.get("ligand") or {}).get("id")
            for e in pl["sequences"]
        }
        ca_id = "O" if "O" not in used_ids else "Z"
        pl["sequences"].append({"ligand": {"id": ca_id, "ccdCodes": ["CA"]}})
    return pl


def build_di_construct_for_host(
    *,
    host_name: str,
    m2_id: str,
    m2_seq: str,
    m2_d_nc_A: float,
    l1: str = DEFAULT_DI_HINGES[0],
    l2: str = DEFAULT_DI_HINGES[1],
    gal3c_a3m: str | None = None,
    cut_index_0based: int | None = None,
) -> dict[str, Any]:
    """Insert a compact `d_NC <= 12 A` Track 2 M2 anchor into `g08_c08` or `A2_step26` with rigid non-GS hinges."""
    if float(m2_d_nc_A) > DI_D_NC_MAX_A:
        raise ValueError(f"Track 2 M2 {m2_id} d_NC={m2_d_nc_A:.2f} A exceeds hard DI limit {DI_D_NC_MAX_A:.1f} A")
    _validate_rigid_hinges(l1, l2)
    m2_s = m2_seq.strip().upper()
    proposals.validate_binder_seq(m2_s, m2_id, exclude_aa="CP", forbid_sequon=True)
    insert_seq = l1.upper() + m2_s + l2.upper()

    hn = host_name.strip().lower()
    if hn == "a2_step26":
        host_seq = A2_STEP26_SEQ
        cut = A2_DEFAULT_CUT_0BASED if cut_index_0based is None else int(cut_index_0based)
        full_seq = host_seq[:cut] + insert_seq + host_seq[cut:]
        proposals.validate_binder_seq(full_seq, f"DI_A2_{m2_id}", exclude_aa="CP", forbid_sequon=True)
        msa_fields: tuple[str, str, list[Any]] = (f">B\n{full_seq}\n", "", [])
        hygiene = f"{full_seq.count('C')}/{full_seq.count('P')}/{proposals.sequon_count(full_seq)}"
    elif hn == "g08_c08":
        host_seq = G08_C08_SEQ
        cut = G08_C08_DEFAULT_CUT_0BASED if cut_index_0based is None else int(cut_index_0based)
        full_seq = host_seq[:cut] + insert_seq + host_seq[cut:]
        # WT-derived human Gal3C host retains native structural Pro; enforce 0 Cys / 0 sequon globally + 0 Pro in insert
        proposals.validate_binder_seq(full_seq, f"DI_g08c08_{m2_id}", exclude_aa="C", forbid_sequon=True)
        proposals.validate_binder_seq(insert_seq, f"DI_g08c08_insert_{m2_id}", exclude_aa="CP", forbid_sequon=True)
        if gal3c_a3m:
            msa_fields = predictor.build_domain_insertion_msa_fields(
                host_a3m=gal3c_a3m, host_seq=host_seq, cut_index=cut, insert_seq=insert_seq
            )
        else:
            msa_fields = (f">B\n{full_seq}\n", "", [])
        hygiene = f"{full_seq.count('C')}/{insert_seq.count('P')}_ins/{proposals.sequon_count(full_seq)}"
    else:
        raise ValueError(f"Unsupported DI host {host_name!r}; expected 'g08_c08' or 'a2_step26'")

    m2_start = cut + len(l1) + 1
    m2_end = m2_start + len(m2_s) - 1
    m1_seg2_start = m2_end + len(l2) + 1
    return {
        "cand_id": f"DI_{hn}_{m2_id}",
        "branch": "C_di",
        "host": hn,
        "m2_id": m2_id,
        "m2_d_nc_A": round(float(m2_d_nc_A), 2),
        "cut_0based": cut,
        "linkers": [l1.upper(), l2.upper()],
        "sequence": full_seq,
        "length": len(full_seq),
        "hygiene": hygiene,
        "m1_ranges_1based": [(1, cut), (m1_seg2_start, len(full_seq))],
        "m2_ranges_1based": [(m2_start, m2_end)],
        "binder_msa_fields": msa_fields,
    }


def _is_wt_gal3c_host_cand(cand: dict[str, Any]) -> bool:
    return str(cand.get("host") or "").strip().lower() == "g08_c08"


def build_move3_apo_af3_json(name: str, cand: dict[str, Any], seed: int) -> dict[str, Any]:
    """Build Move 3 apo monomer AF3 JSON preserving split-column Gal3C MSA for DI_g08_c08 (exclude_aa='') and 0/0/0 for de novo."""
    seq = str(cand["sequence"]).strip().upper()
    if _is_wt_gal3c_host_cand(cand):
        # g08_c08 retains 9 native structural Prolines; enforce 0 Cys / 0 sequon only
        proposals.validate_binder_seq(seq, name, exclude_aa="C", forbid_sequon=True)
    else:
        proposals.validate_binder_seq(seq, name, exclude_aa="CP", forbid_sequon=True)
    msa_fields = cand.get("binder_msa_fields")
    unp = str(msa_fields[0]) if msa_fields else f">A\n{seq}\n"
    return {
        "dialect": "alphafold3",
        "version": 2,
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": seq,
                    "unpairedMsa": unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }


def build_move3_homodimer_af3_json(name: str, cand: dict[str, Any], seed: int) -> dict[str, Any]:
    """Build Move 3 apo 2x homodimer AF3 JSON feeding split-column Gal3C MSA (W10-02/W11-19) to BOTH copies, pairedMsa=''."""
    seq = str(cand["sequence"]).strip().upper()
    if _is_wt_gal3c_host_cand(cand):
        proposals.validate_binder_seq(seq, name, exclude_aa="C", forbid_sequon=True)
    else:
        proposals.validate_binder_seq(seq, name, exclude_aa="CP", forbid_sequon=True)
    msa_fields = cand.get("binder_msa_fields")
    unp = str(msa_fields[0]) if msa_fields else f">A\n{seq}\n"
    return {
        "dialect": "alphafold3",
        "version": 2,
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "sequences": [
            {"protein": {"id": "A", "sequence": seq, "unpairedMsa": unp, "pairedMsa": "", "templates": []}},
            {"protein": {"id": "B", "sequence": seq, "unpairedMsa": unp, "pairedMsa": "", "templates": []}},
        ],
    }


def score_ca2_coordination_from_cif(
    cif_path: Path,
    *,
    winner_gal: str = "M",
    min_coord_A: float = CA2_COORD_MIN_A,
    max_coord_A: float = CA2_COORD_MAX_A,
    min_binder_oxygens: int = CA2_MIN_BINDER_OXYGENS,
) -> dict[str, Any]:
    """Score official AF3 Ca2+ coordination on full994_n624 + CA CIF.

    Enforces:
      - Valid coordination bond window `[2.1, 2.9] A` (`min_coord_A <= d <= max_coord_A`)
      - Separate clash detector `ca2_clash_lt21A` (any binder or glycan heavy atom `< 2.1 A` from `O:CA`)
      - `n_binder_ca_oxygens >= 5` distinct Q/D/E/N oxygen atoms in `[2.1, 2.9] A`
      - `gal_cisdiol_ok`: GAL O3 & O4 BOTH in `[2.1, 2.9] A`
    """
    cx = structure.load_structure(
        cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=SINGLE_GLYCAN_CHAINS
    )
    b_ch = cx.binder
    ca_ch = cx.all_chains.get("O")
    if ca_ch is None or len(ca_ch.xyz) == 0:
        return {
            "ca2_present": False,
            "n_binder_ca_ligands": 0,
            "n_binder_ca_oxygens": 0,
            "ca2_clash_lt21A": 0,
            "ca_gal_o3_A": 99.9,
            "ca_gal_o4_A": 99.9,
            "gal_cisdiol_ok": False,
            "ca2_bridge_ok": False,
        }
    ca_pt = ca_ch.xyz[0]
    lig_res: set[int] = set()
    n_ca_oxygens = 0
    clash_lt21 = 0

    for i in range(len(b_ch.xyz)):
        d = float(np.linalg.norm(b_ch.xyz[i] - ca_pt))
        if d < float(min_coord_A):
            clash_lt21 += 1
            continue
        r_idx = int(b_ch.atom_res[i])
        if b_ch.resnames[r_idx].upper() not in CA2_LIGAND_RESNAMES:
            continue
        if b_ch.elements[i].upper() == "O" or b_ch.atom_names[i].upper().startswith("O"):
            if float(min_coord_A) <= d <= float(max_coord_A):
                n_ca_oxygens += 1
                lig_res.add(r_idx)

    # Check glycan heavy-atom clashes < 2.1 A vs Ca2+
    if len(cx.glycan_xyz) > 0:
        gd = np.linalg.norm(cx.glycan_xyz - ca_pt[None, :], axis=-1)
        clash_lt21 += int(np.sum(gd < float(min_coord_A)))

    # Check winner_gal O3/O4 (and best across terminal GAL chains L, M, N)
    best_o3, best_o4, best_gal = 99.9, 99.9, winner_gal
    for gcid in (winner_gal, "L", "M", "N"):
        gch = cx.glycan_chains.get(gcid)
        if gch is None or gch.n_res == 0:
            continue
        po3 = gch._atom_coord(0, "O3")
        po4 = gch._atom_coord(0, "O4")
        if po3 is not None and po4 is not None:
            d3 = float(np.linalg.norm(po3 - ca_pt))
            d4 = float(np.linalg.norm(po4 - ca_pt))
            if max(d3, d4) < max(best_o3, best_o4):
                best_o3, best_o4, best_gal = d3, d4, gcid

    gal_cisdiol_ok = (
        float(min_coord_A) <= best_o3 <= float(max_coord_A)
        and float(min_coord_A) <= best_o4 <= float(max_coord_A)
    )
    bridge_ok = (
        (n_ca_oxygens >= int(min_binder_oxygens))
        and gal_cisdiol_ok
        and (clash_lt21 == 0)
    )
    return {
        "ca2_present": True,
        "n_binder_ca_ligands": len(lig_res),
        "n_binder_ca_oxygens": int(n_ca_oxygens),
        "ca2_clash_lt21A": int(clash_lt21),
        "best_gal_chain": best_gal,
        "ca_gal_o3_A": round(best_o3, 3),
        "ca_gal_o4_A": round(best_o4, 3),
        "gal_cisdiol_ok": bool(gal_cisdiol_ok),
        "ca2_bridge_ok": bool(bridge_ok),
    }


def _extract_bb_id(d: dict[str, Any]) -> str:
    """Return canonical backbone ID (`bb_id` if present, else strip trailing `_mNN` suffix from `design_id`)."""
    raw = str(d.get("bb_id") or "").strip()
    if raw:
        return raw
    did = str(d.get("design_id") or "").strip()
    return re.sub(r"_m\d+$", "", did)


def load_move2_designs_with_fallback(move2_summary_json: Path | None) -> tuple[list[dict[str, Any]], str]:
    """Load Move 2 designs from `wave12_move2_summary.json`, or fall back to merging track JSONs + local_af2 results.

    Returns `(designs, source_tag)` where `source_tag` is `"summary_json"`, `"fallback_merge"`, or `"none"`.
    """
    if move2_summary_json is None:
        return [], "none"
    if move2_summary_json.exists():
        m2_raw = json.loads(move2_summary_json.read_text(encoding="utf-8"))
        return [dict(r) for r in (m2_raw.get("designs") or [])], "summary_json"

    m2_root = move2_summary_json.parent
    track_files = (
        ("di", "", m2_root / "track_di" / "track_di_designs.json"),
        ("ca2", "M", m2_root / "track_ca2_M" / "track_ca2_M_designs.json"),
        ("ca2", "L", m2_root / "track_ca2_L" / "track_ca2_L_designs.json"),
    )
    rows: list[dict[str, Any]] = []
    for default_track, default_arm, tf in track_files:
        if not tf.exists():
            continue
        raw = json.loads(tf.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else (raw.get("designs") or [])
        for r in items:
            rec_r = dict(r)
            rec_r.setdefault("track", default_track)
            if default_arm and not rec_r.get("ca2_arm"):
                rec_r["ca2_arm"] = default_arm
            rows.append(rec_r)
    if not rows:
        return [], "none"

    apo_p = m2_root / "local_af2" / "apo" / "af2_results.json"
    hd_p = m2_root / "local_af2" / "homodimer" / "af2_hd_results.json"
    m2_p = m2_root / "local_af2" / "m2_multimer" / "af2_m2_results.json"
    apo_map = json.loads(apo_p.read_text(encoding="utf-8")) if apo_p.exists() else {}
    hd_map = json.loads(hd_p.read_text(encoding="utf-8")) if hd_p.exists() else {}
    m2_map = json.loads(m2_p.read_text(encoding="utf-8")) if m2_p.exists() else {}

    for r in rows:
        did = str(r.get("design_id") or "")
        if did in apo_map:
            r.update(apo_map[did])
        if did in hd_map:
            r.update(hd_map[did])
        if did in m2_map:
            r.update(m2_map[did])
    return rows, "fallback_merge"


def dedup_and_rank_di_anchors(
    designs: Sequence[dict[str, Any]],
    *,
    max_di_anchors: int = DEFAULT_MAX_DI_ANCHORS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter AF2-passing DI anchors, deduplicate by `bb_id` (best `apo_plddt`), and separate compact DI vs linear reserve.

    Compact DI anchors (`d_NC <= 12.0 A` & `design_mode != "linear_reserve"`) are sorted by `(d_nc_A, -bsa_A2, -apo_plddt)`
    and capped at `max_di_anchors` (default 6 so all 6 distinct compact BBs enter Pass-1 AF3 pre-triage).
    Linear-reserve anchors (`12.0 < d_NC <= 14.0` or `design_mode == "linear_reserve"`) are returned separately.
    """
    best_compact_by_bb: dict[str, dict[str, Any]] = {}
    best_linear_by_bb: dict[str, dict[str, Any]] = {}

    for d in designs:
        if d.get("track") != "di":
            continue
        if not bool(d.get("geom_pass")):
            continue
        apo_plddt = float(d.get("apo_plddt") or 0.0)
        apo_rmsd = float(d.get("apo_ca_rmsd") if d.get("apo_ca_rmsd") is not None else 99.0)
        if apo_plddt < 88.0 or apo_rmsd > 1.2 or d.get("hd_pass") is not True:
            continue

        geom = d.get("geom") or {}
        d_nc = float(geom.get("d_nc_A", 99.0))
        bsa = float(geom.get("bsa_A2", 0.0))
        dmode = str(d.get("design_mode") or d.get("geom_pass_mode") or geom.get("pass_mode") or "domain_insertion")
        bb_id = _extract_bb_id(d)

        item = dict(d)
        item["bb_id"] = bb_id
        item["design_mode"] = dmode
        item["d_nc_A"] = d_nc
        item["bsa_A2"] = bsa

        if d_nc <= DI_D_NC_MAX_A and dmode != "linear_reserve":
            bucket = best_compact_by_bb
        elif d_nc <= 14.0 or dmode == "linear_reserve":
            bucket = best_linear_by_bb
        else:
            continue

        prev = bucket.get(bb_id)
        cand_key = (-apo_plddt, apo_rmsd, str(item.get("design_id") or ""))
        if prev is None:
            bucket[bb_id] = item
        else:
            prev_key = (
                -float(prev.get("apo_plddt") or 0.0),
                float(prev.get("apo_ca_rmsd") if prev.get("apo_ca_rmsd") is not None else 99.0),
                str(prev.get("design_id") or ""),
            )
            if cand_key < prev_key:
                bucket[bb_id] = item

    compact_ranked = sorted(
        best_compact_by_bb.values(),
        key=lambda x: (float(x["d_nc_A"]), -float(x["bsa_A2"]), -float(x.get("apo_plddt") or 0.0), str(x["design_id"])),
    )
    linear_ranked = sorted(
        best_linear_by_bb.values(),
        key=lambda x: (float(x["d_nc_A"]), -float(x["bsa_A2"]), -float(x.get("apo_plddt") or 0.0), str(x["design_id"])),
    )
    return compact_ranked[: int(max_di_anchors)], linear_ranked


def build_standalone_m2_sushi45_af3_json(
    *,
    name: str,
    full994_seq: str,
    full994_msa_fields: tuple[str, str, list[Any]],
    m2_seq: str,
    seed: int = 101,
) -> dict[str, Any]:
    """Build Pass-1 standalone M2 pre-triage AF3 JSON against bare Sushi4-5 (resids 549..726, 178 aa, bkt 384)."""
    s4s5_seq = full994_seq[PASS1_SUSHI45_START_1BASED - 1 : PASS1_SUSHI45_END_1BASED].strip().upper()
    if len(s4s5_seq) != (PASS1_SUSHI45_END_1BASED - PASS1_SUSHI45_START_1BASED + 1):
        raise ValueError(f"Expected 178-aa Sushi4-5 slice from full994_seq, got len={len(s4s5_seq)}")
    s4s5_unp = predictor.crop_a3m(
        full994_msa_fields[0], PASS1_SUSHI45_START_1BASED - 1, PASS1_SUSHI45_END_1BASED
    )
    if not s4s5_unp.strip():
        s4s5_unp = f">A\n{s4s5_seq}\n"
    m2_s = m2_seq.strip().upper()
    proposals.validate_binder_seq(m2_s, name, exclude_aa="CP", forbid_sequon=True)
    return {
        "dialect": "alphafold3",
        "version": 2,
        "name": str(name).lower(),
        "modelSeeds": [int(seed)],
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": s4s5_seq,
                    "unpairedMsa": s4s5_unp,
                    "pairedMsa": "",
                    "templates": [],
                }
            },
            {
                "protein": {
                    "id": "B",
                    "sequence": m2_s,
                    "unpairedMsa": f">B\n{m2_s}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            },
        ],
    }


def score_standalone_m2_sushi45_cif(cif_path: Path, summary_conf: dict[str, Any]) -> dict[str, Any]:
    """Score standalone M2 pre-triage complex on bare Sushi4-5 (local 1..63 = S4, 64..81 & 122..178 = S5 core)."""
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B", glycan_chain_ids=())
    t_ch, b_ch = cx.target, cx.binder

    def _subset_xyz(ch: structure.ChainAtoms, ranges: Sequence[tuple[int, int]]) -> np.ndarray:
        rset = m1p._expand_1based_ranges(ranges)
        idxs = [ch._res_atom_indices[i] for i, rid in enumerate(ch.resids) if int(rid) in rset]
        if not idxs:
            return np.zeros((0, 3), dtype=np.float64)
        return ch.xyz[np.concatenate(idxs)]

    def _contacted_target_residues(ch: structure.ChainAtoms, ranges: Sequence[tuple[int, int]], b_xyz: np.ndarray, cutoff: float = 4.5) -> int:
        if len(b_xyz) == 0:
            return 0
        rset = m1p._expand_1based_ranges(ranges)
        c2 = float(cutoff) ** 2
        n_res = 0
        for i, rid in enumerate(ch.resids):
            if int(rid) not in rset:
                continue
            r_xyz = ch.xyz[ch._res_atom_indices[i]]
            if len(r_xyz) and float(np.min(np.sum((r_xyz[:, None, :] - b_xyz[None, :, :]) ** 2, axis=-1))) < c2:
                n_res += 1
        return n_res

    s4_xyz = _subset_xyz(t_ch, PASS1_LOCAL_S4_RANGES)
    s5c_xyz = _subset_xyz(t_ch, PASS1_LOCAL_S5C_RANGES)
    hinge_xyz = _subset_xyz(t_ch, PASS1_LOCAL_HINGE_RANGES)
    b_xyz = b_ch.xyz

    m2_s4_c45 = m1p._min_contact_pairs(b_xyz, s4_xyz, 4.5)
    m2_s5c_c45 = m1p._min_contact_pairs(b_xyz, s5c_xyz, 4.5)
    m2_hinge_c45 = m1p._min_contact_pairs(b_xyz, hinge_xyz, 4.5)
    m2_s4_res = _contacted_target_residues(t_ch, PASS1_LOCAL_S4_RANGES, b_xyz, 4.5)
    m2_s5c_res = _contacted_target_residues(t_ch, PASS1_LOCAL_S5C_RANGES, b_xyz, 4.5)
    prot_clash = m1p._min_contact_pairs(b_xyz, t_ch.xyz, 2.2)

    cpi = summary_conf.get("chain_pair_iptm")
    if isinstance(cpi, list) and len(cpi) >= 2 and isinstance(cpi[0], list) and len(cpi[0]) >= 2 and cpi[0][1] is not None:
        prot_iptm = float(cpi[0][1])
    else:
        prot_iptm = float(summary_conf.get("iptm") or 0.0)

    return {
        "prot_iptm": round(prot_iptm, 4),
        "m2_s4": int(m2_s4_c45),
        "m2_s5c": int(m2_s5c_c45),
        "m2_hinge_c45": int(m2_hinge_c45),
        "m2_s4_res": int(m2_s4_res),
        "m2_s5c_res": int(m2_s5c_res),
        "prot_clash_22A": int(prot_clash),
    }


def select_pass1_m2_triage_winners(
    triage_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Apply Pass-1 standalone M2 triage gate on Sushi4-5 (549..726) with explicit 0.45 fallback.

    Strict rule: `m2_s4 >= 10, m2_s5c >= 6, prot_iptm >= 0.55`.
      - If `>= 3` pass strict: select top `<= 4` strict winners (`g08_c08` gets all `<= 4`; `A2_step26` gets top `<= 2`).
      - If `< 3` pass strict: take top `<= 2` with `prot_iptm >= 0.45` (strict winners ranked first, then by `prot_iptm`).
      - If `0` meet `prot_iptm >= 0.45`: select `[]` (`triage_mode="zero_pass_skip_branch_c"`).
    """
    annotated: list[dict[str, Any]] = []
    for r in triage_rows:
        rec_r = dict(r)
        strict_ok = (
            int(rec_r.get("m2_s4") or 0) >= PASS1_M2_STRICT_S4_MIN
            and int(rec_r.get("m2_s5c") or 0) >= PASS1_M2_STRICT_S5C_MIN
            and float(rec_r.get("prot_iptm") or 0.0) >= PASS1_M2_STRICT_IPTM_MIN
        )
        fallback_ok = float(rec_r.get("prot_iptm") or 0.0) >= PASS1_M2_FALLBACK_IPTM_MIN
        rec_r["strict_pass"] = strict_ok
        rec_r["fallback_045_pass"] = fallback_ok
        annotated.append(rec_r)

    annotated.sort(
        key=lambda r: (
            0 if r["strict_pass"] else 1,
            -float(r.get("prot_iptm") or 0.0),
            -(int(r.get("m2_s4") or 0) + int(r.get("m2_s5c") or 0)),
            float(r.get("d_nc_A") if r.get("d_nc_A") is not None else 99.0),
            str(r.get("design_id") or ""),
        )
    )
    strict_winners = [r for r in annotated if r["strict_pass"]]
    if len(strict_winners) >= PASS1_M2_STRICT_MIN_WINNERS:
        triage_mode = "strict"
        selected = strict_winners[:PASS1_M2_MAX_G08_HOSTS]
    else:
        fallback_pool = [r for r in annotated if r["fallback_045_pass"]]
        if not fallback_pool:
            triage_mode = "zero_pass_skip_branch_c"
            selected = []
        else:
            triage_mode = "fallback_045"
            selected = fallback_pool[:PASS1_M2_FALLBACK_MAX_WINNERS]

    return {
        "triage_mode": triage_mode,
        "n_evaluated": len(annotated),
        "n_strict_pass": len(strict_winners),
        "n_selected": len(selected),
        "selected_for_g08_c08": selected[:PASS1_M2_MAX_G08_HOSTS],
        "selected_for_a2_step26": selected[:PASS1_M2_MAX_A2_HOSTS],
        "rows": annotated,
    }


def build_branch_c_from_triage_winners(
    triage_decision: dict[str, Any],
    *,
    gal3c_a3m: str | None = None,
) -> list[dict[str, Any]]:
    """Build Branch C DI constructs ONLY from Pass-1 confirmed M2 winners (`<= 4` into `g08_c08`, `<= 2` into `A2_step26`)."""
    branch_c: list[dict[str, Any]] = []
    for d in triage_decision.get("selected_for_g08_c08") or []:
        branch_c.append(
            build_di_construct_for_host(
                host_name="g08_c08",
                m2_id=str(d["design_id"]),
                m2_seq=str(d["sequence"]).strip().upper(),
                m2_d_nc_A=float(d.get("d_nc_A") if d.get("d_nc_A") is not None else (d.get("geom") or {}).get("d_nc_A", 99.0)),
                gal3c_a3m=gal3c_a3m,
            )
        )
    for d in triage_decision.get("selected_for_a2_step26") or []:
        branch_c.append(
            build_di_construct_for_host(
                host_name="a2_step26",
                m2_id=str(d["design_id"]),
                m2_seq=str(d["sequence"]).strip().upper(),
                m2_d_nc_A=float(d.get("d_nc_A") if d.get("d_nc_A") is not None else (d.get("geom") or {}).get("d_nc_A", 99.0)),
                gal3c_a3m=None,
            )
        )
    return branch_c


def should_trigger_pass2b(pass2a_rows: Sequence[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    """Hit-gate Pass 2B (`full994_bare s102` + `full994_n523_only` + `full994_dual`) on Pass 2A `full994_n624` rows."""
    n624_rows = [r for r in pass2a_rows if r.get("mode") == "full994_n624"]
    max_c45 = max((int(r.get("m1_n624_c45") or 0) for r in n624_rows), default=0)
    max_g_ip = max((float(r.get("n624_glycan_iptm") or 0.0) for r in n624_rows), default=0.0)
    triggered = (max_c45 >= PASS2B_M1_N624_C45_MIN) or (max_g_ip >= PASS2B_N624_G_IP_MIN)
    return triggered, {
        "max_m1_n624_c45": int(max_c45),
        "max_n624_glycan_iptm": round(float(max_g_ip), 4),
        "triggered": bool(triggered),
    }


def harvest_move3_candidates(
    *,
    comp1_redesign_json: Path | None,
    comp1_worker_json: Path | None,
    move2_summary_json: Path | None,
    gal3c_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    comp1_curated_ids: Sequence[str] = DEFAULT_COMP1_CURATED_IDS,
    max_ca2_per_arm: int = 4,
    max_di_anchors: int = DEFAULT_MAX_DI_ANCHORS,
    include_di: bool = True,
    require_di: bool | None = None,
) -> dict[str, Any]:
    """Collect verified Move 3 candidates across Branches A (comp1), B (Ca2+), and C (compact DI M2 anchors)."""
    branch_a: list[dict[str, Any]] = []
    branch_b: list[dict[str, Any]] = []
    branch_c: list[dict[str, Any]] = []
    branch_c_m2_anchors: list[dict[str, Any]] = []
    branch_c_linear_reserve: list[dict[str, Any]] = []
    seen_a_seqs: set[str] = set()

    # Branch A: Stage A comp1 redesign + comp1 029_m02 survivor
    pool_a: dict[str, dict[str, Any]] = {}
    if comp1_redesign_json is not None and comp1_redesign_json.exists():
        raw = json.loads(comp1_redesign_json.read_text(encoding="utf-8"))
        for r in raw.get("designs") or []:
            cid = str(r.get("cand_id") or "")
            if cid:
                pool_a[cid] = r
    if comp1_worker_json is not None and comp1_worker_json.exists():
        raw = json.loads(comp1_worker_json.read_text(encoding="utf-8"))
        for r in (raw if isinstance(raw, list) else raw.get("designs") or []):
            cid = str(r.get("design_id") or "")
            if cid:
                pool_a[cid] = r

    for cid in comp1_curated_ids:
        rec_a = pool_a.get(cid)
        if not rec_a:
            continue
        seq = str(rec_a.get("sequence") or "").strip().upper()
        if not seq or seq in seen_a_seqs:
            continue
        proposals.validate_binder_seq(seq, cid, exclude_aa="CP", forbid_sequon=True)
        seen_a_seqs.add(seq)
        branch_a.append(
            {
                "cand_id": cid,
                "branch": "A_comp1",
                "sequence": seq,
                "length": len(seq),
                "hygiene": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                "m1_ranges_1based": [(1, len(seq))],
                "m2_ranges_1based": [],
                "binder_msa_fields": (f">B\n{seq}\n", "", []),
            }
        )

    # Branch B (Track 3 Ca2+) & Branch C (Track 2 DI) from Move 2 summary JSON OR fallback merge
    designs, move2_source = load_move2_designs_with_fallback(move2_summary_json)

    if designs:
        # Branch B: Ca2+ Arm M & Arm L AF2 survivors (cleanly skipped when 0 pass)
        for arm in ("M", "L"):
            arm_cands = [
                d for d in designs
                if d.get("track") == "ca2"
                and str(d.get("ca2_arm")) == arm
                and bool(d.get("geom_pass"))
                and float(d.get("apo_plddt") or 0.0) >= 88.0
                and float(d.get("apo_ca_rmsd") if d.get("apo_ca_rmsd") is not None else 99.0) <= 1.2
                and (d.get("hd_pass") is True)
            ]
            arm_cands.sort(key=lambda d: (-float(d.get("apo_plddt") or 0.0), float(d.get("apo_ca_rmsd") or 99.0)))
            for d in arm_cands[:max_ca2_per_arm]:
                cid = str(d["design_id"])
                seq = str(d["sequence"]).strip().upper()
                proposals.validate_binder_seq(seq, cid, exclude_aa="CP", forbid_sequon=True)
                branch_b.append(
                    {
                        "cand_id": cid,
                        "branch": "B_ca2",
                        "ca2_arm": arm,
                        "sequence": seq,
                        "length": len(seq),
                        "hygiene": f"{seq.count('C')}/{seq.count('P')}/{proposals.sequon_count(seq)}",
                        "apo_plddt": float(d.get("apo_plddt") or 0.0),
                        "hd_iptm": float(d.get("hd_iptm") or 0.0),
                        "m1_ranges_1based": [(1, len(seq))],
                        "m2_ranges_1based": [],
                    }
                )

        # Branch C: Compact DI M2 anchors deduplicated by bb_id (best apo_plddt), sorted by (d_nc_A, -bsa_A2)
        if include_di:
            compact_anchors, linear_reserve = dedup_and_rank_di_anchors(designs, max_di_anchors=max_di_anchors)
            for d in compact_anchors:
                seq = str(d["sequence"]).strip().upper()
                proposals.validate_binder_seq(seq, str(d["design_id"]), exclude_aa="CP", forbid_sequon=True)
                branch_c_m2_anchors.append(
                    {
                        "design_id": str(d["design_id"]),
                        "bb_id": str(d["bb_id"]),
                        "design_mode": str(d["design_mode"]),
                        "sequence": seq,
                        "length": len(seq),
                        "d_nc_A": round(float(d["d_nc_A"]), 3),
                        "bsa_A2": round(float(d["bsa_A2"]), 2),
                        "apo_plddt": round(float(d.get("apo_plddt") or 0.0), 3),
                        "apo_ca_rmsd": round(float(d.get("apo_ca_rmsd") or 0.0), 3),
                        "hd_iptm": round(float(d.get("hd_iptm") or 0.0), 4),
                    }
                )
            for d in linear_reserve:
                branch_c_linear_reserve.append(
                    {
                        "design_id": str(d["design_id"]),
                        "bb_id": str(d["bb_id"]),
                        "design_mode": str(d["design_mode"]),
                        "d_nc_A": round(float(d["d_nc_A"]), 3),
                        "bsa_A2": round(float(d["bsa_A2"]), 2),
                        "apo_plddt": round(float(d.get("apo_plddt") or 0.0), 3),
                    }
                )
            gal3c_a3m = load_gal3c_a3m_for_g08_c08(gal3c_msa_json) if gal3c_msa_json.exists() else None
            for d in branch_c_m2_anchors:
                for host in ("g08_c08", "a2_step26"):
                    branch_c.append(
                        build_di_construct_for_host(
                            host_name=host,
                            m2_id=d["design_id"],
                            m2_seq=d["sequence"],
                            m2_d_nc_A=d["d_nc_A"],
                            gal3c_a3m=gal3c_a3m if host == "g08_c08" else None,
                        )
                    )

    must_have_di = bool(require_di) if require_di is not None else (bool(include_di) and move2_source != "none")
    if must_have_di and len(branch_c_m2_anchors) == 0:
        raise RuntimeError(
            f"Zero compact DI candidates harvested while --include-di is active "
            f"(move2_summary_json={move2_summary_json}, source={move2_source})"
        )

    return {
        "branch_a": branch_a,
        "branch_b": branch_b,
        "branch_c": branch_c,
        "branch_c_m2_anchors": branch_c_m2_anchors,
        "branch_c_linear_reserve": branch_c_linear_reserve,
        "move2_source": move2_source,
    }


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Strict zero-GPU preflight verifying all 3 branches, CCD:CA schema, 0/0/0, 0 GS linkers, and split-column DI MSA."""
    fb_cif = args.full_bare_cif if args.full_bare_cif.exists() else DEFAULT_LOCAL_FULL_BARE_CIF
    if not fb_cif.exists():
        raise FileNotFoundError(f"full_bare_model.cif not found at {args.full_bare_cif} or {DEFAULT_LOCAL_FULL_BARE_CIF}")
    fb_seq, fb_msa, msa_on_host = fv._load_full994_seq_and_msa(
        args.full_bare_json, fb_cif, allow_cif_fallback=True
    )
    assert fb_msa[1] == "" and fb_msa[2] == []

    # 1. Verify Branch B Ca2+ official AF3 JSON schema (+CCD:CA AND -Ca2+)
    mock_ca2_seq = "ADEFGHIKLMNQRTVWY" * 6  # 102 aa, 0/0/0
    pl_ca_pos = build_ca2_af3_json(
        name="dry_ca2_pos", target_seq=fb_seq, target_msa_fields=fb_msa,
        binder_seq=mock_ca2_seq, glycan_anchors_1based=(fp.FULL994_N624_POS,), include_ca2=True, seed=101,
    )
    pl_ca_neg = build_ca2_af3_json(
        name="dry_ca2_neg", target_seq=fb_seq, target_msa_fields=fb_msa,
        binder_seq=mock_ca2_seq, glycan_anchors_1based=(fp.FULL994_N624_POS,), include_ca2=False, seed=101,
    )
    ligs_pos = [e["ligand"] for e in pl_ca_pos["sequences"] if "ligand" in e]
    ligs_neg = [e["ligand"] for e in pl_ca_neg["sequences"] if "ligand" in e]
    assert len(ligs_pos) == 13 and len(ligs_neg) == 12
    ca_ligs = [lg for lg in ligs_pos if lg["ccdCodes"] == ["CA"]]
    assert len(ca_ligs) == 1 and ca_ligs[0]["id"] == "O"
    # Ca2+ ion chain O must NOT appear in covalent bondedAtomPairs!
    for pair in pl_ca_pos.get("bondedAtomPairs") or []:
        assert pair[0][0] != "O" and pair[1][0] != "O"
    for pl in (pl_ca_pos, pl_ca_neg):
        prots = [e["protein"] for e in pl["sequences"] if "protein" in e]
        assert all(p["pairedMsa"] == "" and p["templates"] == [] for p in prots)

    # 2. Verify Branch C DI construct + split-column MSA padding on BOTH g08_c08 and A2_step26
    mock_m2_seq = "ADEFGHIKLMNQRTVWY" * 5  # 85 aa, 0/0/0
    gal3c_a3m = load_gal3c_a3m_for_g08_c08(args.gal3c_msa_json) if args.gal3c_msa_json.exists() else None
    di_g08 = build_di_construct_for_host(
        host_name="g08_c08", m2_id="mock_m2_di", m2_seq=mock_m2_seq, m2_d_nc_A=9.5, gal3c_a3m=gal3c_a3m
    )
    di_a2 = build_di_construct_for_host(
        host_name="a2_step26", m2_id="mock_m2_di", m2_seq=mock_m2_seq, m2_d_nc_A=9.5
    )
    assert di_g08["binder_msa_fields"][1] == "" and di_g08["binder_msa_fields"][2] == []
    assert di_a2["binder_msa_fields"][1] == "" and di_a2["binder_msa_fields"][2] == []
    g08_recs = predictor.parse_a3m(di_g08["binder_msa_fields"][0])
    assert len(g08_recs[0][1]) == di_g08["length"]
    if len(g08_recs) > 1:
        # Every homolog row must have exact match/gap column count == len(di_g08["sequence"])
        for _hdr, row in g08_recs[1:25]:
            assert sum(1 for ch in row if not ch.islower()) == di_g08["length"]

    # Blocker #1 check: apo & 2x homodimer for DI_g08_c08 accept native Prolines and retain full split-column Gal3C A3M!
    apo_g08 = build_move3_apo_af3_json("dry_apo_g08", di_g08, seed=101)
    hd_g08 = build_move3_homodimer_af3_json("dry_hd_g08", di_g08, seed=101)
    assert len(predictor.parse_a3m(apo_g08["sequences"][0]["protein"]["unpairedMsa"])) == len(g08_recs)
    assert apo_g08["sequences"][0]["protein"]["pairedMsa"] == ""
    assert all(len(predictor.parse_a3m(e["protein"]["unpairedMsa"])) == len(g08_recs) for e in hd_g08["sequences"])
    assert all(e["protein"]["pairedMsa"] == "" and e["protein"]["templates"] == [] for e in hd_g08["sequences"])

    # Blocker #3 + Pass-1 standalone M2 pre-triage check: bare Sushi4-5 (549..726, 178 aa) + M2 fits bkt 384
    pl_m2_s45 = build_standalone_m2_sushi45_af3_json(
        name="dry_p1_m2_s45",
        full994_seq=fb_seq,
        full994_msa_fields=fb_msa,
        m2_seq=mock_m2_seq,
        seed=101,
    )
    p1_prots = [e["protein"] for e in pl_m2_s45["sequences"] if "protein" in e]
    assert len(p1_prots) == 2 and len(p1_prots[0]["sequence"]) == 178
    assert len(p1_prots[0]["sequence"]) + len(p1_prots[1]["sequence"]) <= 384
    assert all(p["pairedMsa"] == "" and p["templates"] == [] for p in p1_prots)

    # Branch A & Branch C selectivity controls (n523_only + dual) fit inside 1536 bucket
    mock_comp_seq = "ADEFGHIKLMNQRTVWY" * 7  # 119 aa, 0/0/0
    pl_n523 = b1.build_batch1_af3_json(
        name="dry_a_n523", target_seq=fb_seq, target_msa_fields=fb_msa,
        binder_seq=mock_comp_seq, binder_msa_fields=(f">B\n{mock_comp_seq}\n", "", []),
        glycan_anchors_1based=(fp.FULL994_N523_POS,), seed=101,
    )
    pl_dual = b1.build_batch1_af3_json(
        name="dry_a_dual", target_seq=fb_seq, target_msa_fields=fb_msa,
        binder_seq=mock_comp_seq, binder_msa_fields=(f">B\n{mock_comp_seq}\n", "", []),
        glycan_anchors_1based=(fp.FULL994_N523_POS, fp.FULL994_N624_POS), seed=101,
    )
    assert len([e for e in pl_n523["sequences"] if "ligand" in e]) == 12
    assert len([e for e in pl_dual["sequences"] if "ligand" in e]) == 24
    assert 994 + len(mock_comp_seq) + 292 <= 1536
    assert 994 + di_g08["length"] + 292 <= 1536

    # 3. Harvest any already-present real candidates (e.g. comp1 029_m02 / redesign / Move 2 or fallback)
    include_di = bool(getattr(args, "include_di", True))
    harvested = harvest_move3_candidates(
        comp1_redesign_json=args.comp1_redesign_json,
        comp1_worker_json=args.comp1_worker_json,
        move2_summary_json=args.move2_summary_json,
        gal3c_msa_json=args.gal3c_msa_json,
        max_ca2_per_arm=args.max_ca2_per_arm,
        max_di_anchors=args.max_di_anchors,
        include_di=include_di,
        require_di=None,
    )
    branch_keys = ("branch_a", "branch_b", "branch_c")
    return {
        "status": "WAVE12_MOVE3_DRY_CHECK_PASS",
        "full994_msa_on_host": msa_on_host,
        "gal3c_msa_rows": len(g08_recs),
        "ca2_ccd_schema_ok": True,
        "ca2_coord_window_A": [CA2_COORD_MIN_A, CA2_COORD_MAX_A],
        "ca2_min_binder_oxygens": CA2_MIN_BINDER_OXYGENS,
        "pass1_m2_triage_bucket": 384,
        "pass1_m2_strict_cutoffs": {
            "m2_s4_min": PASS1_M2_STRICT_S4_MIN,
            "m2_s5c_min": PASS1_M2_STRICT_S5C_MIN,
            "prot_iptm_min": PASS1_M2_STRICT_IPTM_MIN,
            "fallback_iptm_min": PASS1_M2_FALLBACK_IPTM_MIN,
        },
        "pass2b_hit_gate": {
            "m1_n624_c45_min": PASS2B_M1_N624_C45_MIN,
            "n624_g_ip_min": PASS2B_N624_G_IP_MIN,
        },
        "branch_a_selectivity_modes": ["full994_n624", "full994_bare", "full994_n523_only", "full994_dual"],
        "branch_c_selectivity_modes": ["full994_n624", "full994_bare", "full994_n523_only", "full994_dual"],
        "di_split_column_msa_ok": True,
        "di_g08_apo_hd_msa_verified": True,
        "di_d_nc_limit_A": DI_D_NC_MAX_A,
        "di_hinges": list(DEFAULT_DI_HINGES),
        "di_g08_mock_len": di_g08["length"],
        "di_a2_mock_len": di_a2["length"],
        "move2_source": harvested["move2_source"],
        "harvested_counts": {k: len(harvested[k]) for k in branch_keys},
        "harvested_ids": {k: [c["cand_id"] for c in harvested[k]] for k in branch_keys},
        "harvested_m2_anchor_ids": [a["design_id"] for a in harvested["branch_c_m2_anchors"]],
        "harvested_linear_reserve_ids": [a["design_id"] for a in harvested["branch_c_linear_reserve"]],
    }


def _eval_single_full994_mode(
    runner_p2: Any,
    run_dir: Path,
    cand: dict[str, Any],
    *,
    fb_seq: str,
    fb_msa: tuple[str, str, list[Any]],
    mode: str,
    anchors: tuple[int, ...],
    inc_ca: bool,
    mode_seeds: Sequence[int],
) -> list[dict[str, Any]]:
    """Run & score one full994 mode across `mode_seeds` for candidate `cand`."""
    cid, seq, br = cand["cand_id"], cand["sequence"], cand["branch"]
    has_gly = bool(anchors)
    is_dual = len(anchors) == 2
    is_n523_only = len(anchors) == 1 and anchors[0] == fp.FULL994_N523_POS
    rows: list[dict[str, Any]] = []
    for sd in mode_seeds:
        jn = f"{cid}_{mode}_s{sd}".lower()
        if br == "B_ca2":
            pl = build_ca2_af3_json(
                name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, glycan_anchors_1based=anchors, include_ca2=inc_ca, seed=sd,
            )
        else:
            pl = b1.build_batch1_af3_json(
                name=jn, target_seq=fb_seq, target_msa_fields=fb_msa,
                binder_seq=seq, binder_msa_fields=cand["binder_msa_fields"],
                glycan_anchors_1based=anchors, seed=sd,
            )
        cp, sm, _ = rec._run_or_load_af3(runner_p2, run_dir / "pass2_full994" / mode / cid, jn, pl)
        n523_gl_ip = 0.0
        if is_dual:
            ipd = fp.extract_dual_n523_n624_iptms(sm)
            ov_ip = float(ipd["dual_overall_ipTM"])
            pr_ip = float(ipd["dual_prot_ipTM"])
            gl_ip = float(ipd["dual_m1_n624_ipTM"])
            n523_gl_ip = float(ipd["dual_m1_n523_ipTM"])
            geo = m1p.score_split_domain_full994_holo(
                cp,
                m1_ranges_1based=cand["m1_ranges_1based"],
                m2_ranges_1based=cand["m2_ranges_1based"],
                has_n624_glycan=True,
                glycan_chain_ids=DUAL_N624_CHAINS,
                anchor_res_1based=fp.FULL994_N624_POS,
                expected_n_sugars=12,
            )
            geo_n523 = m1p.score_split_domain_full994_holo(
                cp,
                m1_ranges_1based=cand["m1_ranges_1based"],
                m2_ranges_1based=cand["m2_ranges_1based"],
                has_n624_glycan=True,
                glycan_chain_ids=DUAL_N523_CHAINS,
                anchor_res_1based=fp.FULL994_N523_POS,
                expected_n_sugars=12,
            )
            geo["m1_n523_c45"] = int(geo_n523["m1_n624_c45"])
        elif is_n523_only:
            # Single n523_only glycan occupies chain_pair_iptm[1][2:14], identical indexing to single-glycan "n624" mode
            ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
            ov_ip, pr_ip = float(ip["overall_ipTM"]), float(ip["prot_ipTM"])
            gl_ip, n523_gl_ip = 0.0, float(ip["m1_glyco_ipTM"])
            geo = m1p.score_split_domain_full994_holo(
                cp,
                m1_ranges_1based=cand["m1_ranges_1based"],
                m2_ranges_1based=cand["m2_ranges_1based"],
                has_n624_glycan=True,
                glycan_chain_ids=SINGLE_GLYCAN_CHAINS,
                anchor_res_1based=fp.FULL994_N523_POS,
                expected_n_sugars=12,
            )
            geo["m1_n523_c45"] = int(geo["m1_n624_c45"])
            geo["m1_n624_c45"] = 0
        elif has_gly:
            ip = b1.extract_decomposed_fusion_iptms(sm, glycan_mode="n624")
            ov_ip, pr_ip, gl_ip = float(ip["overall_ipTM"]), float(ip["prot_ipTM"]), float(ip["m1_glyco_ipTM"])
            # Explicitly restrict glycan_chain_ids to C..N so Chain O (CA) NEVER corrupts stereo or gly_clash_22A!
            geo = m1p.score_split_domain_full994_holo(
                cp,
                m1_ranges_1based=cand["m1_ranges_1based"],
                m2_ranges_1based=cand["m2_ranges_1based"],
                has_n624_glycan=True,
                glycan_chain_ids=SINGLE_GLYCAN_CHAINS,
                anchor_res_1based=fp.FULL994_N624_POS,
                expected_n_sugars=12,
            )
        else:
            ov_ip = float(sm.get("iptm") or 0.0)
            pr_ip, gl_ip = ov_ip, 0.0
            geo = m1p.score_split_domain_full994_holo(
                cp,
                m1_ranges_1based=cand["m1_ranges_1based"],
                m2_ranges_1based=cand["m2_ranges_1based"],
                has_n624_glycan=False,
                glycan_chain_ids=(),
            )
        ca_geo = (
            score_ca2_coordination_from_cif(cp, winner_gal=str(cand.get("ca2_arm") or "M"))
            if (br == "B_ca2" and inc_ca and has_gly)
            else {}
        )
        rows.append(
            {
                "cand_id": cid, "branch": br, "mode": mode, "seed": sd,
                "overall_iptm": ov_ip, "prot_iptm": pr_ip,
                "n624_glycan_iptm": gl_ip, "n523_glycan_iptm": n523_gl_ip,
                **geo, **ca_geo, "cif": str(cp),
            }
        )
    return rows


def run_move3_screen(
    args: argparse.Namespace,
    *,
    runner_p1_override: Any | None = None,
    runner_p2_override: Any | None = None,
    allow_cif_fallback: bool = False,
) -> dict[str, Any]:
    """Execute official AF3 Move 3 screen on work A100-80GB across Branch A, Branch B (skip if 0), and Pass-1-triaged Branch C."""
    t0_all = time.time()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    include_di = bool(getattr(args, "include_di", True))
    harvested = harvest_move3_candidates(
        comp1_redesign_json=args.comp1_redesign_json,
        comp1_worker_json=args.comp1_worker_json,
        move2_summary_json=args.move2_summary_json,
        gal3c_msa_json=args.gal3c_msa_json,
        max_ca2_per_arm=args.max_ca2_per_arm,
        max_di_anchors=args.max_di_anchors,
        include_di=include_di,
        require_di=include_di,
    )
    fb_seq, fb_msa, _ = fv._load_full994_seq_and_msa(
        args.full_bare_json, args.full_bare_cif, allow_cif_fallback=allow_cif_fallback
    )

    branch_a = list(harvested["branch_a"])
    branch_b = list(harvested["branch_b"])
    m2_anchors = list(harvested["branch_c_m2_anchors"])
    if not branch_b:
        print(f"[{_utc_now()}] [move3] Branch B (B_ca2): 0 Ca2+ survivors harvested -> skipping cleanly.", flush=True)

    apo_rows: list[dict[str, Any]] = []
    hd_rows: list[dict[str, Any]] = []
    f994_rows: list[dict[str, Any]] = []
    pass1_m2_triage: dict[str, Any] = {
        "triage_mode": "skipped_no_di",
        "n_evaluated": 0,
        "n_strict_pass": 0,
        "n_selected": 0,
        "selected_for_g08_c08": [],
        "selected_for_a2_step26": [],
        "rows": [],
    }
    branch_c: list[dict[str, Any]] = []

    # Pass 1 (buckets=(256, 384, 512)): standalone M2 Sushi4-5 pre-triage (bkt 384) -> apo + apo 2x homodimer
    owns_p1 = runner_p1_override is None
    runner_p1 = (
        runner_p1_override
        if runner_p1_override is not None
        else predictor.AF3HotRunner(
            model_dir=args.model_dir, jax_cache_dir=args.jax_cache_dir,
            num_recycles=3, num_diffusion_samples=1, buckets=(256, 384, 512), flash_attention="triton",
        )
    )
    try:
        # 1A) Pass-1 Standalone M2 Pre-Triage against bare Sushi4-5 (549..726, bkt 384)
        if include_di and m2_anchors:
            triage_raw_rows: list[dict[str, Any]] = []
            for anc in m2_anchors:
                m2_id = str(anc["design_id"])
                jn = f"p1_m2_s45_{m2_id}_s{SCREEN_SEEDS[0]}".lower()
                pl = build_standalone_m2_sushi45_af3_json(
                    name=jn,
                    full994_seq=fb_seq,
                    full994_msa_fields=fb_msa,
                    m2_seq=str(anc["sequence"]),
                    seed=SCREEN_SEEDS[0],
                )
                cp, sm, _ = rec._run_or_load_af3(runner_p1, args.run_dir / "pass1_m2_triage" / m2_id, jn, pl)
                sc = score_standalone_m2_sushi45_cif(cp, sm)
                triage_raw_rows.append({**anc, **sc, "cif": str(cp)})
            pass1_m2_triage = select_pass1_m2_triage_winners(triage_raw_rows)
            (args.run_dir / "pass1_m2_triage.json").write_text(
                json.dumps(pass1_m2_triage, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[{_utc_now()}] [move3] Pass-1 M2 Sushi4-5 triage mode={pass1_m2_triage['triage_mode']} "
                f"strict={pass1_m2_triage['n_strict_pass']}/{pass1_m2_triage['n_evaluated']} "
                f"selected={pass1_m2_triage['n_selected']}",
                flush=True,
            )
            if pass1_m2_triage["n_strict_pass"] < PASS1_M2_STRICT_MIN_WINNERS:
                for tr in pass1_m2_triage["rows"]:
                    print(
                        f"  [m2-triage] {tr['design_id']} (bb={tr['bb_id']}): "
                        f"prot_ipTM={tr['prot_iptm']:.3f} m2_s4={tr['m2_s4']} (res={tr['m2_s4_res']}) "
                        f"m2_s5c={tr['m2_s5c']} (res={tr['m2_s5c_res']}) strict={tr['strict_pass']}",
                        flush=True,
                    )
            if pass1_m2_triage["triage_mode"] == "zero_pass_skip_branch_c":
                print(
                    f"[{_utc_now()}] [move3] WARNING: 0/{pass1_m2_triage['n_evaluated']} M2 anchors met "
                    f"prot_ipTM >= {PASS1_M2_FALLBACK_IPTM_MIN}; skipping Branch C full994 cleanly "
                    f"(details saved to {args.run_dir / 'pass1_m2_triage.json'}).",
                    flush=True,
                )
            else:
                gal3c_a3m = load_gal3c_a3m_for_g08_c08(args.gal3c_msa_json) if args.gal3c_msa_json.exists() else None
                branch_c = build_branch_c_from_triage_winners(pass1_m2_triage, gal3c_a3m=gal3c_a3m)

        all_cands = branch_a + branch_b + branch_c
        if not all_cands:
            raise RuntimeError("No Move 3 candidates remaining after harvest & Pass-1 triage")

        # 1B) Pass-1 apo + apo 2x homodimer (+ apo+CA / apo-CA for Branch B)
        for c in all_cands:
            cid, seq, br = c["cand_id"], c["sequence"], c["branch"]
            for sd in SCREEN_SEEDS:
                if br == "B_ca2":
                    for inc_ca, tag_ca in ((True, "apo_ca"), (False, "apo_noca")):
                        jn = f"{cid}_{tag_ca}_s{sd}".lower()
                        pl = build_ca2_af3_json(name=jn, target_seq=None, target_msa_fields=None, binder_seq=seq, include_ca2=inc_ca, seed=sd)
                        cp, sm, conf = rec._run_or_load_af3(runner_p1, args.run_dir / "pass1_apo" / cid, jn, pl)
                        ar = m1p.score_apo_monomer(cp, sm, conf, m1_ranges_1based=c["m1_ranges_1based"], m2_ranges_1based=c["m2_ranges_1based"])
                        apo_rows.append({"cand_id": cid, "branch": br, "mode": tag_ca, "seed": sd, **ar, "cif": str(cp)})
                else:
                    jn = f"{cid}_apo_s{sd}".lower()
                    pl = build_move3_apo_af3_json(jn, c, seed=sd)
                    cp, sm, conf = rec._run_or_load_af3(runner_p1, args.run_dir / "pass1_apo" / cid, jn, pl)
                    ar = m1p.score_apo_monomer(cp, sm, conf, m1_ranges_1based=c["m1_ranges_1based"], m2_ranges_1based=c["m2_ranges_1based"])
                    apo_rows.append({"cand_id": cid, "branch": br, "mode": "apo", "seed": sd, **ar, "cif": str(cp)})

                # Apo 2x homodimer (feeds split-column Gal3C A3M for DI_g08_c08 per W10-02/W11-19!)
                jn_hd = f"{cid}_hd_s{sd}".lower()
                pl_hd = build_move3_homodimer_af3_json(jn_hd, c, seed=sd)
                cp_hd, sm_hd, conf_hd = rec._run_or_load_af3(runner_p1, args.run_dir / "pass1_hd" / cid, jn_hd, pl_hd)
                hr = fv.score_apo_homodimer(cp_hd, sm_hd, conf_hd)
                hd_rows.append({"cand_id": cid, "branch": br, "seed": sd, **hr, "cif": str(cp_hd)})
    finally:
        if owns_p1:
            m1a._release_af3_runner(runner_p1)
        del runner_p1
        gc.collect()

    # Pass 2 (buckets=(1280, 1536)): Hit-gated full994 screen (Pass 2A -> Pass 2B on hits)
    pass2b_gate_log: dict[str, dict[str, Any]] = {}
    owns_p2 = runner_p2_override is None
    runner_p2 = (
        runner_p2_override
        if runner_p2_override is not None
        else predictor.AF3HotRunner(
            model_dir=args.model_dir, jax_cache_dir=args.jax_cache_dir,
            num_recycles=3, num_diffusion_samples=1, buckets=(1280, 1536), flash_attention="triton",
        )
    )
    try:
        for c in all_cands:
            cid, br = c["cand_id"], c["branch"]
            if br == "B_ca2":
                ca2_specs: tuple[tuple[str, tuple[int, ...], bool, tuple[int, ...]], ...] = (
                    ("full994_n624_ca", (fp.FULL994_N624_POS,), True, SCREEN_SEEDS),
                    ("full994_n624_noca", (fp.FULL994_N624_POS,), False, SCREEN_SEEDS),
                    ("full994_bare_ca", (), True, SCREEN_SEEDS),
                )
                for mode, anchors, inc_ca, mode_seeds in ca2_specs:
                    f994_rows.extend(
                        _eval_single_full994_mode(
                            runner_p2, args.run_dir, c,
                            fb_seq=fb_seq, fb_msa=fb_msa,
                            mode=mode, anchors=anchors, inc_ca=inc_ca, mode_seeds=mode_seeds,
                        )
                    )
                continue

            # Pass 2A for Branch A (comp1) AND Branch C (DI): full994_n624 (s101, s102) + full994_bare (s101)
            pass2a_specs: tuple[tuple[str, tuple[int, ...], bool, tuple[int, ...]], ...] = (
                ("full994_n624", (fp.FULL994_N624_POS,), False, SCREEN_SEEDS),
                ("full994_bare", (), False, (SCREEN_SEEDS[0],)),
            )
            p2a_rows: list[dict[str, Any]] = []
            for mode, anchors, inc_ca, mode_seeds in pass2a_specs:
                p2a_rows.extend(
                    _eval_single_full994_mode(
                        runner_p2, args.run_dir, c,
                        fb_seq=fb_seq, fb_msa=fb_msa,
                        mode=mode, anchors=anchors, inc_ca=inc_ca, mode_seeds=mode_seeds,
                    )
                )
            f994_rows.extend(p2a_rows)

            # Hit-gated Pass 2B: full994_bare (s102) + full994_n523_only (s101) + full994_dual (s101)
            trig, gate_info = should_trigger_pass2b(p2a_rows)
            pass2b_gate_log[cid] = {"branch": br, **gate_info}
            if trig:
                pass2b_specs: tuple[tuple[str, tuple[int, ...], bool, tuple[int, ...]], ...] = (
                    ("full994_bare", (), False, (SCREEN_SEEDS[1],)),
                    ("full994_n523_only", (fp.FULL994_N523_POS,), False, (SCREEN_SEEDS[0],)),
                    ("full994_dual", (fp.FULL994_N523_POS, fp.FULL994_N624_POS), False, (SCREEN_SEEDS[0],)),
                )
                for mode, anchors, inc_ca, mode_seeds in pass2b_specs:
                    f994_rows.extend(
                        _eval_single_full994_mode(
                            runner_p2, args.run_dir, c,
                            fb_seq=fb_seq, fb_msa=fb_msa,
                            mode=mode, anchors=anchors, inc_ca=inc_ca, mode_seeds=mode_seeds,
                        )
                    )
    finally:
        if owns_p2:
            m1a._release_af3_runner(runner_p2)
        del runner_p2
        gc.collect()

    completed_utc = _utc_now()
    summary = {
        "completed_utc": completed_utc,
        "elapsed_s": round(time.time() - t0_all, 1),
        "move2_source": harvested["move2_source"],
        "n_candidates": len(all_cands),
        "branch_counts": {
            "A_comp1": len(branch_a),
            "B_ca2": len(branch_b),
            "C_di": len(branch_c),
        },
        "pass1_m2_triage": pass1_m2_triage,
        "pass2b_gate": pass2b_gate_log,
        "pass2b_triggered_ids": [cid for cid, info in pass2b_gate_log.items() if info["triggered"]],
        "apo_rows": apo_rows,
        "homodimer_rows": hd_rows,
        "full994_rows": f994_rows,
    }
    (args.run_dir / "wave12_move3_af3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.run_dir / ".done_wave12_move3_af3_screen").write_text(completed_utc + "\n", encoding="utf-8")
    print(f"WAVE12_MOVE3_DONE elapsed_s={summary['elapsed_s']} n_cands={len(all_cands)}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 12 Move 3: Official AF3 Full-Target Screen (comp1 + Ca2+ + DI).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--jax-cache-dir", type=str, default=str(b1.DEFAULT_JAX_CACHE))
    ap.add_argument("--full-bare-cif", type=Path, default=Path(b1.DEFAULT_FULL_BARE_CIF))
    ap.add_argument("--full-bare-json", type=Path, default=Path(b1.DEFAULT_FULL_BARE_JSON))
    ap.add_argument("--comp1-redesign-json", type=Path, default=DEFAULT_COMP1_REDESIGN_JSON)
    ap.add_argument("--comp1-worker-json", type=Path, default=DEFAULT_COMP1_WORKER_JSON)
    ap.add_argument("--move2-summary-json", type=Path, default=DEFAULT_MOVE2_SUMMARY_JSON)
    ap.add_argument("--gal3c-msa-json", type=Path, default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--max-ca2-per-arm", type=int, default=4)
    ap.add_argument("--max-di-anchors", type=int, default=DEFAULT_MAX_DI_ANCHORS)
    ap.add_argument("--include-di", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        print(json.dumps(run_dry_check(args), indent=2))
        return 0
    run_move3_screen(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
