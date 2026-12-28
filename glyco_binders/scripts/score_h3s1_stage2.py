#!/usr/bin/env python3
"""Score `rfd4_colab_h3_*` (`h3s1_*`) Stage-1A Apo 1x and Stage-2 (`Apo 3x`, `Apo 2x`, `Holo`) on `work`.

Defaults to `MG3H3a` (`rfd4_colab_h3_v2_29_l1_1_sol01`):
  1. Scores all Stage-1A `Apo 1x` (`h3s1_<short_id>_s1a_apo1x_*`) outputs on `work` -> `stage1a_summary.tsv`.
  2. Scores all Stage-2 `Apo 3x`, `Apo 2x`, and `Holo Sushi4+A3G3F` (`9` trimers = `3` BBs x `WLT7h/MCMC6h/HBNet5h`)
     with `--relax` ON -> `stage2_summary.tsv` (matching `stage2_s1_6h7h_summary.tsv` schema + Stage-1A fields).
  3. For every clean trimer winner (`holo_n_intact>=3`, `3/3` Gal, `ch_pi=3`, `o4=True`, `core_fuc=0`,
     `bare_clash=0`, `severe_18A=0`, `tip_splay<=0.5`, `stalk_com<=12.0`), builds a C-term `GSHHHHHH`
     (magenta) His6-tagged PyMOL `.pse` on `work` into `results/thick_core_trimers_2026-12-02/` using locked
     external naming (`MG3H3a_S1a_SMP1_<Stalk>_CHis_Tri.pse`, etc.).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from af3_hall import structure  # noqa: E402
import enqueue_colab_rfd4_mg3_div_s1_h3 as enq_h3  # noqa: E402
import enqueue_fixed_head_s1_6h7h as s1_6h7h  # noqa: E402
import enqueue_mg3v2_29_stage2 as e29  # noqa: E402
import relax_before_score as rbs  # noqa: E402
import run_fixed_head_trimer_design as fht  # noqa: E402
import run_mini_gal3_v2 as mg3v2  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import score_fixed_head_stage1a_apo as s1a  # noqa: E402
import score_fixed_head_stage2 as s2_fht  # noqa: E402
import score_fixed_head_stage2_s1_6h7h as s2_6h7h  # noqa: E402
import score_mg3v2_29_s1_stage1a_and_enqueue_stage2 as s1a_29  # noqa: E402
import score_mg3v2_29_s1_stage2 as s1_29  # noqa: E402
import score_mg3v2_stage1b_holo3x as s1b_mg3  # noqa: E402
import score_mini_gal3_v2_stage2 as s2_mg3  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402
import wave14_gal_triad_geometry as w14  # noqa: E402

DEFAULT_SHARD_DIR: Path = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "mini_gal3_div_75_120"
    / "s1_h3_elbow_colab"
    / "streamed"
    / "rfd4_colab_h3_v2_29_l1_1_sol01"
)
DEFAULT_PSE_DEST_DIR: Path = REPO_ROOT / "results" / "thick_core_trimers_2026-12-02"
DEFAULT_REF_CIF: Path = fht.DEFAULT_REF_CIF
DEFAULT_PYMOL_PYTHON: Path = Path("<DATA_ROOT>/miniforge3/envs/pymol/bin/python")

APO3X_RE = re.compile(r"^(?P<cand_id>.+)_apo_3x_s(?P<seed>\d+)$")
APO2X_RE = re.compile(r"^(?P<cand_id>.+)_apo_2x_s(?P<seed>\d+)$")
HOLO_RE = re.compile(r"^(?P<cand_id>.+)_pos_n624_a3g3f_s(?P<seed>\d+)$")

STALK_META: dict[str, tuple[str, str, int]] = {
    "wlt7h": ("cctri7h_ext", "WLT7h", 54),
    "mcmc6h": ("cctri6h_mcmc1", "MCMC6h", 47),
    "hbnet5h": ("hbnet_cctri_5h_n18", "HBNet5h", 40),
}

CLEAN_WINNER_GATES: dict[str, float] = {
    "holo_n_intact_min": 3,
    "holo_n_gal_req": 3,
    "holo_ch_pi_min": 3,
    "holo_core_fuc_max": 0,
    "holo_bare_clash_max": 0,
    "holo_severe_18A_max": 0,
    "holo_tip_splay_max_A": 0.5,
    "holo_stalk_com_max_A": 12.0,
}

STAGE2_H3S1_FIELDS: tuple[str, ...] = (
    *s2_6h7h.STAGE2_S1_6H7H_FIELDS,
    "head_id",
    "elbow_len",
    "elbow_seq",
    "stage1a_apo_pass",
    "stage1a_ptm",
    "stage1a_plddt",
    "stage1a_core_rmsd_A",
    "stage1a_h3_helix_frac",
    "stage1a_end_aim_ok",
    "apo3x_head_plddt_min",
    "apo3x_head_plddt_mean",
    "winner_clean",
    "winner_reject_reasons",
    "external_name",
    "external_pse",
    "holo_selected_cif",
    "holo_af3_json",
    "sequence",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any, *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent, default=str) + "\n", encoding="utf-8")
    return path


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if r.get(k) is None else r.get(k) for k in fieldnames})
    return path


def _load_stream_summary(shard_dir: Path) -> dict[str, dict[str, Any]]:
    path = shard_dir / "summary.tsv"
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            cid = str(row.get("cand_id") or "").strip()
            if cid:
                out[cid] = dict(row)
    return out


def _load_enqueue_manifest(shard_dir: Path) -> dict[str, Any]:
    path = shard_dir / "af3_enqueue_manifest.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def infer_h3s1_construct_meta(
    cand_id: str,
    seq: str,
    *,
    stream_rows: Mapping[str, Mapping[str, Any]],
    head_id: str = "v2_split_nc_3h_29_l1_1_sol01",
    head_len: int = 118,
) -> dict[str, Any]:
    """Resolve `base_cand_id`, `stalk_short`, `stalk_id`, and exact head/elbow/stalk spans."""
    s = str(seq).strip().upper()
    stalk_short = ""
    base_cid = cand_id
    for suf in ("wlt7h", "mcmc6h", "hbnet5h"):
        tag = f"_{suf}"
        if cand_id.endswith(tag):
            stalk_short = suf
            base_cid = cand_id[: -len(tag)]
            break
    if not stalk_short:
        raise ValueError(f"Cannot infer stalk suffix (wlt7h/mcmc6h/hbnet5h) from cand_id={cand_id!r}")

    stalk_id, stalk_ext, stalk_len = STALK_META[stalk_short]
    s_row = stream_rows.get(base_cid, {})
    eff_head_len = int(s_row.get("head_len") or head_len)
    eff_head_id = str(s_row.get("head_id") or head_id)
    sub_len = len(s) if s else int(s_row.get("head_len") or head_len) + int(s_row.get("elbow_len") or 0) + stalk_len
    cc_start = sub_len - stalk_len
    elbow_len = max(0, cc_start - eff_head_len)
    elbow_seq = s[eff_head_len:cc_start] if s else str(s_row.get("elbow_seq") or "")
    if s:
        hyg = e29.verify_mg3v2_subunit_hygiene(s, label=cand_id)
        s36_idx0 = int(hyg["s36_start_idx0"])
    else:
        s36_idx0 = 27

    return {
        "cand_id": cand_id,
        "base_cand_id": base_cid,
        "head_id": eff_head_id,
        "head_len": eff_head_len,
        "elbow_len": elbow_len,
        "elbow_seq": elbow_seq,
        "stalk_id": stalk_id,
        "stalk_short": stalk_short,
        "stalk_ext": stalk_ext,
        "stalk_len": stalk_len,
        "promo_eligible": True,
        "subunit_len": sub_len,
        "sequence": s,
        "s36_start_idx0": s36_idx0,
        "s36_span_0based": (s36_idx0, s36_idx0 + mg3v2.GAL3_V2_LEN),
        "head_spans_0based": [(0, eff_head_len)],
        "new_spans_0based": [(eff_head_len, cc_start)] if cc_start > eff_head_len else [],
        "cc_start_idx0": cc_start,
        "cc_len": stalk_len,
        "cc_idx": list(range(cc_start, cc_start + stalk_len)),
        "head_idx": list(range(0, eff_head_len)),
        "stream_rank": int(s_row.get("rank") or 999),
    }


def _resolve_holo_af3_json(shard_dir: Path, shard_name: str, job_name: str, pred_dir: Path) -> Path:
    for p in (
        shard_dir / "af3_shards" / shard_name / f"{job_name}.json",
        shard_dir / "af3_ready" / "stage2_holo_s101" / f"{job_name}.json",
        shard_dir / "af3_ready" / "stage2_holo_s202" / f"{job_name}.json",
        pred_dir / f"{job_name}_data.json",
    ):
        if p.exists():
            return p
    return shard_dir / "af3_shards" / shard_name / f"{job_name}.json"


def build_external_trimer_name(
    *,
    base_cand_id: str,
    bb_bridge_map: Mapping[str, str],
    stalk_short: str,
    head_code: str = "MG3H3a",
) -> str:
    """Build locked external name `<head_code>_<S1a|S1b|...>_<SMP1|SMP2>_<WLT7h|MCMC6h|HBNet5h>_CHis_Tri`."""
    bridge = bb_bridge_map.get(base_cand_id, "S1a")
    if base_cand_id.endswith("_sol01"):
        seq_code = "SMP1"
    elif base_cand_id.endswith("_sol02"):
        seq_code = "SMP2"
    elif base_cand_id.endswith("_nat"):
        seq_code = "NAT"
    else:
        seq_code = "SMP1"
    stalk_ext = STALK_META[stalk_short][1]
    return f"{head_code}_{bridge}_{seq_code}_{stalk_ext}_CHis_Tri"


def evaluate_clean_trimer_winner(
    row: Mapping[str, Any],
    gates: Mapping[str, float] = CLEAN_WINNER_GATES,
) -> tuple[bool, str]:
    """Evaluate strict clean trimer winner criteria (`3/3` Gal, `ch_pi>=3`, `o4=True`, `0` core-Fuc/bare clash, `>=3/10` intact, tight splay/COM)."""
    reasons: list[str] = []
    holo_status = str(row.get("holo_status") or "")
    if not holo_status.startswith("SCORED"):
        return False, f"holo_status={holo_status or 'MISSING'}"

    n_intact = int(row.get("holo_n_intact") or 0)
    if n_intact < int(gates["holo_n_intact_min"]):
        reasons.append(f"holo_n_intact={n_intact}<{int(gates['holo_n_intact_min'])}")
    n_gal = int(row.get("holo_n_gal") or 0)
    if n_gal != int(gates["holo_n_gal_req"]):
        reasons.append(f"holo_n_gal={n_gal}!={int(gates['holo_n_gal_req'])}")
    ch_pi = int(row.get("holo_ch_pi") or 0)
    if ch_pi < int(gates["holo_ch_pi_min"]):
        reasons.append(f"holo_ch_pi={ch_pi}<{int(gates['holo_ch_pi_min'])}")
    if str(row.get("holo_o4_hbond_ok")).lower() != "true":
        reasons.append(f"holo_o4_hbond_ok={row.get('holo_o4_hbond_ok')}")
    core_fuc = int(row.get("holo_core_fuc") or 0)
    if core_fuc > int(gates["holo_core_fuc_max"]):
        reasons.append(f"holo_core_fuc={core_fuc}>{int(gates['holo_core_fuc_max'])}")
    bare_clash = int(row.get("holo_bare_clash") or 0)
    if bare_clash > int(gates["holo_bare_clash_max"]):
        reasons.append(f"holo_bare_clash={bare_clash}>{int(gates['holo_bare_clash_max'])}")
    sev = int(row.get("holo_severe_clashes_18A") or 0)
    if sev > int(gates["holo_severe_18A_max"]):
        reasons.append(f"holo_severe_18A={sev}>{int(gates['holo_severe_18A_max'])}")
    h_splay = float(row["holo_tip_splay_A"]) if row.get("holo_tip_splay_A") not in (None, "") else 99.9
    if h_splay > float(gates["holo_tip_splay_max_A"]):
        reasons.append(f"holo_tip_splay={h_splay:.3f}>{gates['holo_tip_splay_max_A']}")
    h_com = (
        float(row["holo_stalk_com_dist_max_A"])
        if row.get("holo_stalk_com_dist_max_A") not in (None, "")
        else 99.9
    )
    if h_com > float(gates["holo_stalk_com_max_A"]):
        reasons.append(f"holo_stalk_com_max={h_com:.2f}>{gates['holo_stalk_com_max_A']}")
    return len(reasons) == 0, "; ".join(reasons)


def _extract_head_reference_geom(
    *,
    head_id: str,
    holo_cif: Path,
    w16b_ref_cif: Path = DEFAULT_REF_CIF,
) -> dict[str, Any]:
    """Extract `w16b`-aligned fixed-head reference geometry for any `HEAD_SHARD_SPECS` head."""
    axis = s1a._extract_w16b_axis_and_chain_b_ref(w16b_ref_cif)
    ref_head = enq_h3.extract_head_w16b_fixed_reference(
        head_id=head_id,
        holo_cif=holo_cif,
        w16b_ref_cif=w16b_ref_cif,
    )
    head_seq = str(ref_head["head_seq"])
    head_ca = np.asarray(
        [dict((an, xyz) for _, an, xyz in atoms)["CA"] for _, _, atoms in ref_head["chains_bcd"]["B"]["head"]],
        dtype=np.float64,
    )
    if len(head_ca) != len(head_seq):
        raise ValueError(f"Expected {len(head_seq)} core CAs for {head_id}, got {len(head_ca)}")
    return {
        "head_id": head_id,
        "head_seq": head_seq,
        "head_len": len(head_seq),
        "o_heads": np.asarray(axis["o_heads"], dtype=np.float64),
        "u_hat": np.asarray(axis["u_hat"], dtype=np.float64),
        "ref_b_g88_ca": np.asarray(axis["ref_b_g88_ca"], dtype=np.float64),
        "ref_head_core_ca": head_ca,
    }


def score_single_h3s1_stage1a_sample(
    sample_dir: Path,
    *,
    ref_geom: Mapping[str, Any],
    shard_id: str = "",
    plddt_min: float = s1a_29.PLDDT_MIN,
    core_rmsd_max_A: float = s1a_29.CORE_RMSD_MAX_A,
) -> dict[str, Any]:
    """Score one `h3s1` Stage-1A `Apo 1x` AF3 output against `w16b`-aligned fixed head."""
    sample_dir = Path(sample_dir)
    job_name = sample_dir.name
    model_cif = sample_dir / f"{job_name}_model.cif"
    if not model_cif.exists():
        cifs = sorted(sample_dir.glob("*_model.cif"))
        if not cifs:
            raise FileNotFoundError(f"No *_model.cif in {sample_dir}")
        model_cif = cifs[0]
    conf_json = sample_dir / f"{job_name}_confidences.json"
    if not conf_json.exists():
        confs = [p for p in sorted(sample_dir.glob("*_confidences.json")) if not p.name.endswith("_summary_confidences.json")]
        if not confs:
            raise FileNotFoundError(f"No *_confidences.json in {sample_dir}")
        conf_json = confs[0]
    sum_json = sample_dir / f"{job_name}_summary_confidences.json"
    if not sum_json.exists():
        sums = sorted(sample_dir.glob("*_summary_confidences.json"))
        sum_json = sums[0] if sums else sum_json

    conf = json.loads(conf_json.read_text(encoding="utf-8"))
    summ = json.loads(sum_json.read_text(encoding="utf-8")) if sum_json.exists() else {}

    head_seq = str(ref_geom["head_seq"])
    head_len = int(ref_geom["head_len"])
    cx = structure.load_structure(model_cif, target_chain="A", binder_chain="A", glycan_chain_ids=None)
    ch = cx.all_chains["A"]
    seq = "".join(mg3v2.AA3_TO_1.get(str(rn).strip().upper(), "X") for rn in ch.resnames)
    if not seq.startswith(head_seq):
        raise ValueError(f"{job_name}: predicted Chain A does not start with fixed head_seq ({ref_geom.get('head_id')})")
    if len(seq) <= head_len:
        raise ValueError(f"{job_name}: expected H3 elbow after fixed head_seq (len={len(seq)}, head_len={head_len})")

    hyg = e29.verify_mg3v2_subunit_hygiene(seq, label=job_name)
    plddt_mean, ca_plddts = s1a._extract_chain_a_plddts(cx, conf)
    plddt_ca_mean = float(np.mean(ca_plddts)) if ca_plddts else 0.0
    ext_idx = list(range(head_len, len(seq)))
    plddt_h3 = float(np.mean([ca_plddts[i] for i in ext_idx]))

    ss = mg3v2._assign_residue_ss(ch)
    h3_helix_frac = float(sum(1 for i in ext_idx if ss[i] == "H")) / float(len(ext_idx))

    all_ca = ch.ca_coords()
    pred_core_ca = all_ca[:head_len]
    ref_core_ca = np.asarray(ref_geom["ref_head_core_ca"], dtype=np.float64)
    rot, mc, tc = structure.kabsch_align(pred_core_ca, ref_core_ca)
    aligned_core_ca = (pred_core_ca - mc) @ rot + tc
    core_rmsd = float(np.sqrt(np.mean(np.sum((aligned_core_ca - ref_core_ca) ** 2, axis=-1))))

    aligned_all_ca = (all_ca - mc) @ rot + tc
    p_end = aligned_all_ca[-1]
    o_heads = np.asarray(ref_geom["o_heads"], dtype=np.float64)
    u_hat = np.asarray(ref_geom["u_hat"], dtype=np.float64)
    v_end = p_end - o_heads
    end_z = float(np.dot(v_end, u_hat))
    end_r = float(np.linalg.norm(v_end - end_z * u_hat))
    dist_g88 = float(np.linalg.norm(p_end - np.asarray(ref_geom["ref_b_g88_ca"], dtype=np.float64)))
    aim_dist = s1a_29._aim_box_distance(end_r, end_z)
    end_aim_ok = bool(
        s1a_29.AIM_R_RANGE_A[0] <= end_r <= s1a_29.AIM_R_RANGE_A[1]
        and s1a_29.AIM_Z_RANGE_A[0] <= end_z <= s1a_29.AIM_Z_RANGE_A[1]
    )

    reasons: list[str] = []
    if plddt_mean < float(plddt_min):
        reasons.append(f"pLDDT={plddt_mean:.2f}<{plddt_min}")
    if core_rmsd > float(core_rmsd_max_A):
        reasons.append(f"core_rmsd={core_rmsd:.3f}>{core_rmsd_max_A}")

    return {
        "cand_id": s1a_29._cand_id_from_29_apo_job(job_name),
        "job_name": job_name,
        "shard_id": shard_id,
        "apo_pass": len(reasons) == 0,
        "selected_stage2": False,
        "seq_len": len(seq),
        "elbow_len": len(ext_idx),
        "elbow_seq": seq[head_len:],
        "ptm": round(float(summ.get("ptm") or 0.0), 4),
        "pLDDT_mean": round(plddt_mean, 2),
        "pLDDT_ca_mean": round(plddt_ca_mean, 2),
        "pLDDT_H3": round(plddt_h3, 2),
        "core_29_ca_rmsd_A": round(core_rmsd, 3),
        "h3_helix_frac": round(h3_helix_frac, 3),
        "end_point_r_A": round(end_r, 2),
        "end_point_z_A": round(end_z, 2),
        "end_aim_ok": end_aim_ok,
        "aim_box_dist_A": round(aim_dist, 2),
        "dist_to_ref_g88_A": round(dist_g88, 2),
        "fraction_disordered": round(float(summ.get("fraction_disordered") or 0.0), 3),
        "has_clash": float(summ.get("has_clash") or 0.0),
        "n_cys": int(hyg["n_cys"]),
        "n_denovo_pro": int(hyg["n_pro_de_novo"]),
        "n_sequons": int(hyg["n_sequons"]),
        "reject_reasons": "; ".join(reasons),
        "apo_cif": str(model_cif),
        "sequence": seq,
    }


def score_stage1a_for_shard(
    *,
    shard_dir: Path,
    ref_cif: Path = DEFAULT_REF_CIF,
) -> dict[str, Any]:
    """Score Stage-1A `Apo 1x` predictions under `<shard_dir>/af3_out_colab/h3s1_*_s1a_apo1x_*`."""
    colab_root = shard_dir / "af3_out_colab"
    stream_rows = _load_stream_summary(shard_dir)
    manifest = _load_enqueue_manifest(shard_dir)
    shard_id = str(manifest.get("shard_id") or shard_dir.name)
    spec = enq_h3.HEAD_SHARD_SPECS[1]
    for sh in enq_h3.HEAD_SHARD_SPECS:
        if str(sh["shard_id"]) == shard_id:
            spec = sh
            break

    ref_geom = _extract_head_reference_geom(
        head_id=str(spec["head_id"]),
        holo_cif=Path(spec["holo_cif"]),
        w16b_ref_cif=ref_cif,
    )

    s1a_rows: list[dict[str, Any]] = []
    for sdir in sorted(colab_root.glob("h3s1_*_s1a_apo1x_*")):
        val_dir = sdir / "val_af3"
        if not val_dir.is_dir():
            continue
        for pdir in sorted(val_dir.iterdir()):
            if not pdir.is_dir() or not w16b._is_af3_job_complete(pdir, num_samples=1):
                continue
            r = score_single_h3s1_stage1a_sample(pdir, ref_geom=ref_geom, shard_id=sdir.name)
            cid = str(r["cand_id"])
            if cid in stream_rows:
                r["stream_rank"] = int(stream_rows[cid].get("rank") or 999)
            s1a_rows.append(r)

    s1a_rows.sort(
        key=lambda r: (
            0 if r["apo_pass"] else 1,
            int(r.get("stream_rank") or 999),
            float(r["core_29_ca_rmsd_A"]),
            -float(r["pLDDT_mean"]),
        )
    )
    for idx, r in enumerate(s1a_rows, start=1):
        r["rank"] = idx

    s1a_tsv = shard_dir / "stage1a_summary.tsv"
    _write_tsv(s1a_tsv, s1a_rows, s1a_29.STAGE1A_29_FIELDS)
    _write_json(shard_dir / "stage1a_summary.json", {"scored_utc": _utc_now(), "rows": s1a_rows})
    return {
        "stage1a_tsv": str(s1a_tsv),
        "n_stage1a": len(s1a_rows),
        "n_stage1a_pass": sum(1 for r in s1a_rows if r["apo_pass"]),
        "by_cand_id": {str(r["cand_id"]): r for r in s1a_rows},
    }


def _render_winner_his6_pses(
    *,
    winner_rows: Sequence[Mapping[str, Any]],
    shard_dir: Path,
    pse_dest_dir: Path,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
) -> list[dict[str, Any]]:
    """Build C-term `GSHHHHHH` (magenta) PyMOL `.pse`s for clean winners using `build_wetlab_testables_pse_and_md.py`."""
    if not winner_rows:
        return []
    if not Path(pymol_py).exists():
        raise FileNotFoundError(f"PyMOL python not found at {pymol_py}")

    pse_work_dir = shard_dir / "stage2_his6_pse_work"
    pse_work_dir.mkdir(parents=True, exist_ok=True)
    pse_dest_dir = Path(pse_dest_dir)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)

    specs: list[dict[str, Any]] = []
    for idx, row in enumerate(winner_rows, start=1):
        ext_name = str(row["external_name"])
        seq = str(row["sequence"]).strip().upper()
        cif_p = str(row.get("holo_cif") or "")
        if not seq or not cif_p or not Path(cif_p).exists():
            continue
        pse_name = f"{ext_name}.pse"
        specs.append(
            {
                "order_index": idx,
                "construct_id": ext_name,
                "cand_id": str(row["cand_id"]),
                "arm": "Arm 4",
                "bare_len": len(seq),
                "bare_seq": seq,
                "expected_seq": f"{seq}GSHHHHHH",
                "tag_mode": "cterm",
                "tag_seq": "GSHHHHHH",
                "is_trimer": True,
                "binder_chains": ["B", "C", "D"],
                "cif_path": cif_p,
                "pse_filename": pse_name,
                "pse_work": str(pse_work_dir / pse_name),
                "pse_dest": str(pse_dest_dir / pse_name),
            }
        )

    if not specs:
        return []

    spec_path = pse_work_dir / "his6_render_specs.json"
    _write_json(spec_path, specs)

    runner_code = """
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[2])))
import build_wetlab_testables_pse_and_md as bwt

specs = json.loads(pathlib.Path(sys.argv[1]).read_text())
out = []
for sp in specs:
    res = bwt.render_his6_pse_for_construct(sp, pathlib.Path(sp["pse_work"]))
    res["cand_id"] = sp["cand_id"]
    res["pse_dest"] = sp["pse_dest"]
    out.append(res)
    print("RENDERED_HIS6_PSE", sp["pse_work"], "tag_atoms=", res["his6_tag_atoms"], flush=True)
pathlib.Path(sys.argv[3]).write_text(json.dumps(out, indent=2) + "\\n")
"""
    runner_path = pse_work_dir / "_run_his6_render.py"
    runner_path.write_text(runner_code.lstrip(), encoding="utf-8")
    out_meta_path = pse_work_dir / "his6_render_results.json"
    proc = subprocess.run(
        [str(pymol_py), str(runner_path), str(spec_path), str(GLYCO_SCRIPTS_DIR), str(out_meta_path)],
        text=True,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PyMOL His6 rendering failed:\n{proc.stdout}\n{proc.stderr}")

    rendered_meta = json.loads(out_meta_path.read_text(encoding="utf-8"))
    for sp in specs:
        shutil.copy2(sp["pse_work"], sp["pse_dest"])
    return rendered_meta


def score_h3s1_all(
    *,
    shard_dir: Path = DEFAULT_SHARD_DIR,
    summary_tsv: Path | None = None,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    ref_cif: Path = DEFAULT_REF_CIF,
    full_bare_cif: Path | None = None,
    pymol_py: Path = DEFAULT_PYMOL_PYTHON,
    head_code: str = "MG3H3a",
    relax: bool = True,
    render_pse: bool = True,
    winner_gates: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Score Stage-1A + Stage-2 (`Apo 3x`, `Apo 2x`, `Holo`) and build His6 `.pse`s for clean winners."""
    shard_dir = Path(shard_dir)
    summary_tsv = Path(summary_tsv) if summary_tsv is not None else (shard_dir / "stage2_summary.tsv")
    eff_winner_gates = dict(CLEAN_WINNER_GATES)
    if winner_gates is not None:
        eff_winner_gates.update({k: float(v) for k, v in winner_gates.items()})
    colab_root = shard_dir / "af3_out_colab"
    stream_rows = _load_stream_summary(shard_dir)
    manifest = _load_enqueue_manifest(shard_dir)
    head_id = str(manifest.get("head_id") or "v2_split_nc_3h_29_l1_1_sol01")

    # 0. Stage-1A Apo 1x
    s1a_res = score_stage1a_for_shard(shard_dir=shard_dir, ref_cif=ref_cif)
    s1a_by_cid = s1a_res["by_cand_id"]

    # Map base_cand_id -> S1a/S1b/S1c in deterministic Stage-2 rank order
    stage2_bases = list(manifest.get("stage2_base_cand_ids") or [])
    if not stage2_bases:
        stage2_bases = sorted(stream_rows.keys(), key=lambda c: int(stream_rows[c].get("rank") or 999))[:3]
    bb_bridge_map = {cid: f"S1{chr(ord('a') + i)}" for i, cid in enumerate(stage2_bases)}

    owned_relaxer = (
        rbs.PreScoreRelaxer(try_tmol_for_glycans=False, openmm_platform="auto", on_fail="skip")
        if relax
        else None
    )
    try:
        # 1. Apo 3x
        apo3x_by_cid: dict[str, dict[str, Any]] = {}
        for sdir in sorted(colab_root.glob("h3s1_*_s2_apo3x_*")):
            val_dir = sdir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO3X_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                run_name = pdir.name
                raw_cif = pdir / f"{run_name}_model.cif"
                summ = json.loads((pdir / f"{run_name}_summary_confidences.json").read_text(encoding="utf-8"))
                conf = json.loads((pdir / f"{run_name}_confidences.json").read_text(encoding="utf-8"))
                cif_p = Path(rbs.relax_cif_before_score(raw_cif, relaxer=owned_relaxer)["relaxed_cif"]) if relax else raw_cif

                cx = structure.load_structure(cif_p, target_chain="A", binder_chain="B", glycan_chain_ids=None)
                chains = ("A", "B", "C")
                ch_list = [cx.all_chains[c] for c in chains]
                seq_a = opta_sc._extract_chain_seq1(ch_list[0])
                meta = infer_h3s1_construct_meta(cid, seq_a, stream_rows=stream_rows, head_id=head_id)
                cc_s, cc_len, cc_idx, head_idx = (
                    int(meta["cc_start_idx0"]),
                    int(meta["cc_len"]),
                    meta["cc_idx"],
                    meta["head_idx"],
                )
                geom = mg3v2._fit_c3_axis_and_radii(ch_list, cc_start_idx0=cc_s, cc_len=cc_len)
                com_stats = s2_fht.compute_stalk_com_dists(ch_list, cc_start_idx0=cc_s, cc_len=cc_len)
                c3_perm = opta_sc.compute_c3_perm_rmsd(ch_list)
                stalk_c3_perm = opta_sc.compute_c3_perm_rmsd(ch_list, res_range=(cc_s, cc_s + cc_len))
                pae_stats = s2_fht._compute_stalk_pae_and_ipsae(
                    cx=cx, conf=conf, binder_chains=chains, cc_start_idx0=cc_s, cc_len=cc_len
                )
                stalk_pl = [s2_fht._extract_chain_ca_plddts_from_conf(raw_cif, c, cc_idx, conf) for c in chains]
                head_pl = [s2_fht._extract_chain_ca_plddts_from_conf(raw_cif, c, head_idx, conf) for c in chains]
                orient = s2_mg3._compute_stalk_orientation_diag(cif_p, cc_start_idx0=cc_s, cc_len=cc_len, chain_ids=chains)
                clashes = opta_sc.compute_interchain_severe_clashes(cif_p, binder_chains=chains, cutoff_A=1.8)

                apo3x_by_cid[cid] = {
                    **meta,
                    "apo3x_seed": seed,
                    "apo3x_ranking_score": round(float(summ.get("ranking_score") or 0.0), 4),
                    "apo3x_ptm": round(float(summ.get("ptm") or 0.0), 4),
                    "apo3x_iptm": round(float(summ.get("iptm") or 0.0), 4),
                    "apo3x_tip_splay_A": round(float(geom["tip_splay_A"]), 3),
                    "apo3x_stalk_com_dist_mean_A": com_stats["stalk_com_dist_mean_A"],
                    "apo3x_stalk_com_dist_max_A": com_stats["stalk_com_dist_max_A"],
                    "apo3x_c3_perm_rmsd_A": c3_perm,
                    "apo3x_stalk_c3_perm_rmsd_A": stalk_c3_perm,
                    "apo3x_stalk_ipsae_min": pae_stats["stalk_ipsae_min"],
                    "apo3x_stalk_ipsae_pae": pae_stats["stalk_ipsae_pae"],
                    "apo3x_stalk_mean_pae_A": pae_stats["stalk_mean_pae_A"],
                    "apo3x_stalk_mean_pae_max_A": pae_stats["stalk_mean_pae_max_A"],
                    "apo3x_stalk_plddt_min": round(float(min(stalk_pl)), 2),
                    "apo3x_stalk_plddt_mean": round(float(np.mean(stalk_pl)), 2),
                    "apo3x_head_plddt_min": round(float(min(head_pl)), 2),
                    "apo3x_head_plddt_mean": round(float(np.mean(head_pl)), 2),
                    "apo3x_stalk_orientation": orient["stalk_orientation_obs"],
                    "apo3x_head_ca_rmsd_max_A": "",
                    "apo3x_inter_clashes_18A": int(clashes),
                    "apo3x_cif": str(cif_p),
                }

        # 2. Apo 2x
        apo2x_by_cid: dict[str, dict[str, Any]] = {}
        for sdir in sorted(colab_root.glob("h3s1_*_s2_apo2x_*")):
            val_dir = sdir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = APO2X_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                apo2x_by_cid[cid] = s2_mg3.score_hd2x_prediction(
                    pdir, monomer_id=cid, seed=seed, shard_id=sdir.name, relax=relax, relaxer=owned_relaxer
                )

        # 3. Holo Sushi4 + A3G3F (s101 + s202)
        holo_jobs_by_cid: dict[str, list[tuple[int, Path, Path]]] = {}
        for sdir in sorted(colab_root.glob("h3s1_*_s2_holo_*")):
            val_dir = sdir / "val_af3"
            if not val_dir.is_dir():
                continue
            for pdir in sorted(val_dir.iterdir()):
                if not pdir.is_dir():
                    continue
                m = HOLO_RE.match(pdir.name)
                if not m or not w16b._is_af3_job_complete(pdir, num_samples=1):
                    continue
                cid = str(m.group("cand_id"))
                seed = int(m.group("seed"))
                jp = _resolve_holo_af3_json(shard_dir, sdir.name, pdir.name, pdir)
                if jp.exists():
                    holo_jobs_by_cid.setdefault(cid, []).append((seed, pdir, jp))

        holo_by_cid: dict[str, dict[str, Any]] = {}
        if holo_jobs_by_cid:
            fb_cif = w14.resolve_full_bare_cif(full_bare_cif)
            fb_map = structure.load_full_bare_steric_map(fb_cif, exclude_ranges=((549, 726),))
            for cid, seed_runs in sorted(holo_jobs_by_cid.items()):
                sorted_runs = sorted(seed_runs, key=lambda t: t[0])
                meta = apo3x_by_cid.get(cid)
                if meta is None:
                    raw_j = json.loads(sorted_runs[0][2].read_text(encoding="utf-8"))
                    seq_h = str(raw_j["sequences"][1]["protein"]["sequence"]).strip().upper()
                    meta = infer_h3s1_construct_meta(cid, seq_h, stream_rows=stream_rows, head_id=head_id)

                cc_s = int(meta["cc_start_idx0"])
                cc_len = int(meta["cc_len"])
                cand_spec = {
                    "cand_id": cid,
                    "head_id": str(meta["head_id"]),
                    "stalk_id": str(meta["stalk_id"]),
                    "topology": "head_n_stalk_c",
                    "subunit_len": int(meta["subunit_len"]),
                    "cc_start_idx0": cc_s,
                    "cc_len": cc_len,
                    "expected_orientation": "PARALLEL_C3",
                    "head_res_ranges_1based": list(s1b_mg3.MG3V2_REF_S36_SPAN_1BASED),
                }
                h_row, h_det = opta_sc._score_seed_runs_holo(
                    cand=cand_spec,
                    seed_runs=sorted_runs,
                    full_bare_map=fb_map,
                    relax=relax,
                    relaxer=owned_relaxer,
                    head_pose_ref_cif=ref_cif if Path(ref_cif).exists() else None,
                )
                scored_cif = str(h_det.get("scored_cif") or "")
                selected_cif = str(h_det.get("selected_cif") or "")
                best_af3_json = ""
                for s_val, _pdir, jp in sorted_runs:
                    if int(h_row.get("best_seed") or -1) == int(s_val):
                        best_af3_json = str(jp)
                        break

                com_h = {"stalk_com_dist_mean_A": "", "stalk_com_dist_max_A": ""}
                stalk_pl_mean_h: float | str = ""
                if scored_cif and Path(scored_cif).exists():
                    cx_h = structure.load_structure(
                        Path(scored_cif), target_chain="A", binder_chain="B", glycan_chain_ids=None
                    )
                    com_h = s2_fht.compute_stalk_com_dists(
                        [cx_h.all_chains[c] for c in ("B", "C", "D")],
                        cc_start_idx0=cc_s,
                        cc_len=cc_len,
                    )
                    best_conf = None
                    for s_val, pdir, _jp in sorted_runs:
                        if int(h_row.get("best_seed") or -1) == int(s_val):
                            sname = str(h_row.get("best_sample") or "")
                            cfile = pdir / sname / "confidences.json"
                            if not cfile.is_file():
                                cfile = pdir / f"{pdir.name}_confidences.json"
                            if cfile.is_file():
                                best_conf = json.loads(cfile.read_text(encoding="utf-8"))
                            break
                    if best_conf is not None:
                        cc_idx = list(range(cc_s, cc_s + cc_len))
                        pl_list = [
                            mg3v2._extract_cc_ca_plddt(cx_h, bc, cc_idx, best_conf)
                            for bc in ("B", "C", "D")
                        ]
                        stalk_pl_mean_h = round(float(np.mean(pl_list)), 2)

                holo_by_cid[cid] = {
                    "holo_status": f"SCORED({len(sorted_runs)}seeds)",
                    "holo_seeds_scored": ",".join(str(t[0]) for t in sorted_runs),
                    "holo_pass": h_row.get("optA_holo_pass"),
                    "holo_intact": h_row.get("intact"),
                    "holo_n_intact": h_row.get("n_intact_samples"),
                    "holo_n_samples": h_row.get("n_samples_inspected"),
                    "holo_best_seed": h_row.get("best_seed"),
                    "holo_best_sample": h_row.get("best_sample"),
                    "holo_n_gal": h_row.get("n_gals_engaged"),
                    "holo_ch_pi": h_row.get("ch_pi_trp_tyr_gal"),
                    "holo_o4_hbond_ok": h_row.get("o4_hbond_ok"),
                    "holo_core_fuc": h_row.get("core_fuc_c45"),
                    "holo_bare_clash": h_row.get("full_bare_clash_3A"),
                    "holo_severe_clashes_18A": h_row.get("severe_clashes_18A"),
                    "holo_tip_splay_A": h_row.get("tip_splay_A"),
                    "holo_stalk_com_dist_mean_A": com_h["stalk_com_dist_mean_A"],
                    "holo_stalk_com_dist_max_A": com_h["stalk_com_dist_max_A"],
                    "holo_c3_perm_rmsd_A": h_row.get("c3_perm_rmsd_A"),
                    "holo_stalk_mean_pae_max_A": h_row.get("stalk_mean_pae_max_A"),
                    "holo_stalk_plddt_min": h_row.get("stalk_plddt_min"),
                    "holo_stalk_plddt_mean": stalk_pl_mean_h,
                    "holo_stalk_ipsae_pae": h_row.get("stalk_ipsae_pae_only_min"),
                    "holo_stalk_ipsae_min": h_row.get("stalk_ipsae_min"),
                    "holo_gal_iptm": h_row.get("gal_iptm_mean"),
                    "holo_per_gal_iptm_L": h_row.get("per_gal_iptm_L"),
                    "holo_per_gal_iptm_M": h_row.get("per_gal_iptm_M"),
                    "holo_per_gal_iptm_N": h_row.get("per_gal_iptm_N"),
                    "holo_head_pose_rmsd_A": h_row.get("head_pose_rmsd_A"),
                    "holo_head_pose_max_rot_deg": h_row.get("head_pose_max_rot_deg"),
                    "holo_head_rotated": h_row.get("head_rotated"),
                    "holo_sushi4_polar_bsa_A2": h_row.get("sushi4_polar_bsa_A2"),
                    "holo_sushi4_hyd_bsa_A2": h_row.get("sushi4_hyd_bsa_A2"),
                    "holo_reject_reasons": h_row.get("reject_reasons"),
                    "holo_cif": scored_cif,
                    "holo_selected_cif": selected_cif,
                    "holo_af3_json": best_af3_json,
                }
    finally:
        if owned_relaxer is not None:
            owned_relaxer.close()

    all_cids = sorted(set(apo3x_by_cid) | set(apo2x_by_cid) | set(holo_by_cid))
    merged_rows: list[dict[str, Any]] = []
    for cid in all_cids:
        ar = apo3x_by_cid.get(cid, {})
        hd = apo2x_by_cid.get(cid)
        hr = holo_by_cid.get(cid)
        row: dict[str, Any] = {k: ar.get(k) for k in STAGE2_H3S1_FIELDS if k in ar}
        if not row:
            row["cand_id"] = cid
        base_cid = str(row.get("base_cand_id") or "")
        stalk_short = str(row.get("stalk_short") or "")

        s1a_row = s1a_by_cid.get(base_cid, {})
        row.update(
            {
                "stage1a_apo_pass": s1a_row.get("apo_pass", ""),
                "stage1a_ptm": s1a_row.get("ptm", ""),
                "stage1a_plddt": s1a_row.get("pLDDT_mean", ""),
                "stage1a_core_rmsd_A": s1a_row.get("core_29_ca_rmsd_A", ""),
                "stage1a_h3_helix_frac": s1a_row.get("h3_helix_frac", ""),
                "stage1a_end_aim_ok": s1a_row.get("end_aim_ok", ""),
            }
        )

        if hd is not None:
            d_ipsae_pae = float(hd["hd2x_ipsae_pae_only_min"])
            d_iptm = float(hd["hd2x_iptm"])
            row.update(
                {
                    "apo2x_seed": hd["seed"],
                    "apo2x_dimer_ipsae_pae": d_ipsae_pae,
                    "apo2x_dimer_ipsae_min": hd["hd2x_ipsae_min"],
                    "apo2x_dimer_iptm": d_iptm,
                    "apo2x_chain_pair_iptm": hd["hd2x_chain_pair_iptm"],
                    "apo2x_ptm": hd["hd2x_ptm"],
                    "apo2x_mean_pae_max": hd["hd2x_mean_pae_max"],
                    "apo2x_plddt_min": hd["hd2x_plddt_min"],
                    "apo2x_safe": hd["hd2x_safe"],
                }
            )
            if ar:
                d_ip = round(float(ar["apo3x_stalk_ipsae_pae"]) - d_ipsae_pae, 4)
                d_tm = round(float(ar["apo3x_iptm"]) - d_iptm, 4)
                row["delta_ipsae_pae_3x_minus_2x"] = d_ip
                row["delta_iptm_3x_minus_2x"] = d_tm
                row["trimer_gt_dimer"] = bool((d_ip > 0.0) and (d_tm > 0.0))
            else:
                row["trimer_gt_dimer"] = False
        else:
            row["trimer_gt_dimer"] = False

        if hr is not None:
            row.update({k: v for k, v in hr.items() if k in STAGE2_H3S1_FIELDS})
        else:
            row["holo_status"] = "PENDING_OR_RUNNING"

        c_ok, c_reasons = s2_6h7h.evaluate_cluster1_s1_6h7h_gate(row)
        w_ok, w_reasons = evaluate_clean_trimer_winner(row, gates=eff_winner_gates)
        ext_name = build_external_trimer_name(
            base_cand_id=base_cid,
            bb_bridge_map=bb_bridge_map,
            stalk_short=stalk_short,
            head_code=head_code,
        )
        row["cluster_pass"] = c_ok
        row["cluster_reject_reasons"] = c_reasons
        row["winner_clean"] = w_ok
        row["winner_reject_reasons"] = w_reasons
        row["external_name"] = ext_name
        row["external_pse"] = str(Path(pse_dest_dir) / f"{ext_name}.pse") if w_ok else ""
        merged_rows.append(row)

    merged_rows.sort(
        key=lambda r: (
            0 if r["winner_clean"] else 1,
            0 if r["cluster_pass"] else 1,
            float(r["holo_tip_splay_A"]) if r.get("holo_tip_splay_A") not in (None, "") else 99.9,
            -float(r["holo_gal_iptm"]) if r.get("holo_gal_iptm") not in (None, "") else 0.0,
            str(r["cand_id"]),
        )
    )

    winners = [r for r in merged_rows if r["winner_clean"]]
    rendered_pses: list[dict[str, Any]] = []
    if render_pse and winners:
        rendered_pses = _render_winner_his6_pses(
            winner_rows=winners,
            shard_dir=shard_dir,
            pse_dest_dir=pse_dest_dir,
            pymol_py=pymol_py,
        )

    _write_tsv(summary_tsv, merged_rows, STAGE2_H3S1_FIELDS)
    payload = {
        "scored_utc": _utc_now(),
        "shard_dir": str(shard_dir),
        "head_code": head_code,
        "n_stage1a": s1a_res["n_stage1a"],
        "n_stage1a_pass": s1a_res["n_stage1a_pass"],
        "n_constructs": len(merged_rows),
        "n_apo3x_scored": len(apo3x_by_cid),
        "n_apo2x_scored": len(apo2x_by_cid),
        "n_holo_scored": len(holo_by_cid),
        "n_clean_winners": len(winners),
        "clean_winner_cand_ids": [r["cand_id"] for r in winners],
        "clean_winner_external_names": [r["external_name"] for r in winners],
        "rendered_pses": rendered_pses,
        "stage1a_tsv": s1a_res["stage1a_tsv"],
        "summary_tsv": str(summary_tsv),
        "rows": merged_rows,
    }
    _write_json(summary_tsv.with_suffix(".json"), payload)
    return payload


def run_remote_on_work(
    *,
    shard_dir: Path = DEFAULT_SHARD_DIR,
    summary_tsv: Path | None = None,
    pse_dest_dir: Path = DEFAULT_PSE_DEST_DIR,
    head_code: str = "MG3H3a",
    relax: bool = True,
    render_pse: bool = True,
    winner_tip_splay_max: float = float(CLEAN_WINNER_GATES["holo_tip_splay_max_A"]),
    winner_stalk_com_max: float = float(CLEAN_WINNER_GATES["holo_stalk_com_max_A"]),
    work_host: str = "work",
    work_repo: str = "<DATA_ROOT>/protein-design",
) -> dict[str, Any]:
    """Sync shard AF3 outputs + scripts to `work`, score & render His6 PSEs on `work`, and pull back."""
    shard_dir = Path(shard_dir).resolve()
    summary_tsv = Path(summary_tsv).resolve() if summary_tsv is not None else (shard_dir / "stage2_summary.tsv")
    pse_dest_dir = Path(pse_dest_dir).resolve()

    rel_sh = shard_dir.relative_to(REPO_ROOT)
    rel_sum = summary_tsv.relative_to(REPO_ROOT)
    rel_pse = pse_dest_dir.relative_to(REPO_ROOT)
    work_sh = f"{work_repo}/{rel_sh}"
    work_sum = f"{work_repo}/{rel_sum}"
    work_pse = f"{work_repo}/{rel_pse}"

    sync_scripts = [
        _THIS_FILE,
        GLYCO_SCRIPTS_DIR / "build_wetlab_testables_pse_and_md.py",
        GLYCO_SCRIPTS_DIR / "enqueue_colab_rfd4_mg3_div_s1_h3.py",
        GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2_s1_6h7h.py",
        GLYCO_SCRIPTS_DIR / "score_mg3v2_29_s1_stage1a_and_enqueue_stage2.py",
        GLYCO_SCRIPTS_DIR / "score_mg3v2_29_s1_stage2.py",
        GLYCO_SCRIPTS_DIR / "score_optA_holo_a3g3f.py",
        GLYCO_SCRIPTS_DIR / "score_fixed_head_stage2.py",
        GLYCO_SCRIPTS_DIR / "score_mini_gal3_v2_stage2.py",
        GLYCO_SCRIPTS_DIR / "score_mg3v2_stage1b_holo3x.py",
        GLYCO_SCRIPTS_DIR / "relax_before_score.py",
    ]
    subprocess.run(
        ["rsync", "-az", *[str(p) for p in sync_scripts], f"{work_host}:{work_repo}/glyco_binders/scripts/"],
        check=True,
    )
    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", work_host, f"mkdir -p {shlex.quote(work_sh)} {shlex.quote(str(Path(work_sum).parent))} {shlex.quote(work_pse)}"],
        check=True,
    )
    sync_items = [
        p
        for p in (
            shard_dir / "summary.tsv",
            shard_dir / "af3_enqueue_manifest.json",
            shard_dir / "af3_ready",
            shard_dir / "af3_shards",
            shard_dir / "af3_out_colab",
        )
        if p.exists()
    ]
    subprocess.run(
        ["rsync", "-az", "--exclude=*.tar.gz", *[str(p) for p in sync_items], f"{work_host}:{work_sh}/"],
        check=True,
    )

    relax_flag = "--relax" if relax else "--no-relax"
    render_flag = "--render-pse" if render_pse else "--no-render-pse"
    remote_cmd = (
        f"cd {shlex.quote(work_repo)} && <DATA_ROOT>/miniforge3/envs/afhall/bin/python "
        f"glyco_binders/scripts/{_THIS_FILE.name} "
        f"--shard-dir {shlex.quote(work_sh)} --summary-tsv {shlex.quote(work_sum)} "
        f"--pse-dest-dir {shlex.quote(work_pse)} --head-code {shlex.quote(head_code)} "
        f"--winner-tip-splay-max {float(winner_tip_splay_max)} "
        f"--winner-stalk-com-max {float(winner_stalk_com_max)} "
        f"{relax_flag} {render_flag}"
    )
    proc = subprocess.run(["ssh", "-o", "BatchMode=yes", work_host, remote_cmd], text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"work scoring failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    remote_res = json.loads(proc.stdout)
    summary_tsv.parent.mkdir(parents=True, exist_ok=True)
    pse_dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rsync",
            "-az",
            f"{work_host}:{work_sh}/stage1a_summary.tsv",
            f"{work_host}:{work_sh}/stage1a_summary.json",
            f"{work_host}:{work_sum}",
            f"{work_host}:{work_sum.removesuffix('.tsv') + '.json'}",
            f"{summary_tsv.parent}/",
        ],
        check=True,
    )
    if remote_res.get("rendered_pses"):
        subprocess.run(["rsync", "-az", f"{work_host}:{work_pse}/", f"{pse_dest_dir}/"], check=True)
    return remote_res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score h3s1 Stage-1A + Stage-2 AF3 shards and render His6 PSEs.")
    ap.add_argument("--shard-dir", type=Path, default=DEFAULT_SHARD_DIR)
    ap.add_argument("--summary-tsv", type=Path, default=None)
    ap.add_argument("--pse-dest-dir", type=Path, default=DEFAULT_PSE_DEST_DIR)
    ap.add_argument("--ref-cif", type=Path, default=DEFAULT_REF_CIF)
    ap.add_argument("--full-bare-cif", type=Path, default=None)
    ap.add_argument("--pymol-python", type=Path, default=DEFAULT_PYMOL_PYTHON)
    ap.add_argument("--head-code", default="MG3H3a")
    ap.add_argument(
        "--winner-tip-splay-max",
        type=float,
        default=float(CLEAN_WINNER_GATES["holo_tip_splay_max_A"]),
    )
    ap.add_argument(
        "--winner-stalk-com-max",
        type=float,
        default=float(CLEAN_WINNER_GATES["holo_stalk_com_max_A"]),
    )
    ap.add_argument("--relax", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--render-pse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--remote-work", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.remote_work:
        res = run_remote_on_work(
            shard_dir=args.shard_dir,
            summary_tsv=args.summary_tsv,
            pse_dest_dir=args.pse_dest_dir,
            head_code=args.head_code,
            relax=args.relax,
            render_pse=args.render_pse,
            winner_tip_splay_max=args.winner_tip_splay_max,
            winner_stalk_com_max=args.winner_stalk_com_max,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
        return 0

    eff_gates = dict(CLEAN_WINNER_GATES)
    eff_gates["holo_tip_splay_max_A"] = float(args.winner_tip_splay_max)
    eff_gates["holo_stalk_com_max_A"] = float(args.winner_stalk_com_max)
    res = score_h3s1_all(
        shard_dir=args.shard_dir,
        summary_tsv=args.summary_tsv,
        pse_dest_dir=args.pse_dest_dir,
        ref_cif=args.ref_cif,
        full_bare_cif=args.full_bare_cif,
        pymol_py=args.pymol_python,
        head_code=args.head_code,
        relax=args.relax,
        render_pse=args.render_pse,
        winner_gates=eff_gates,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
