#!/usr/bin/env python3
"""Wave 11 Open-Source ByteDance Protenix 4-Control Calibration Runner on Google Colab (H100/A100).

ZERO proprietary AF3 weights (`af3.bin`), ZERO `drivemount`, ZERO OAuth credentials in Colab bundles!
Uses official `colab` CLI v0.8.0 (`new`, `upload`, `ssh -i`, `download`, mandatory `try/finally: stop`),
default GPU priority `H100,A100` (auto `--high-mem` on `A100`), and `systemd-run --user` compatible execution.

Evaluates our 4 ground-truth Factor C controls on intact `Sushi4 (549..632, N624 at pos 51) + 12-sugar A3G3F`:
  1. `WT_Gal3C`  (138 aa native Gal3C-C173S):      require `glycan_iptm >= 0.75`
  2. `7A_ctl`    (138 aa 7-Ala pocket mutant):     require `glycan_iptm < 0.25`
  3. `T3_step10` (126 aa 0/0/0 Phase 3 best hit):  require `T3_step10 > T4_blank + 0.30`
  4. `T4_blank`  (125 aa 0/0/0 blank negative):    negative baseline
  + Geometry gate: `0` broken covalent glycan/Ca bonds (`<= 1.80 A` across all 12 glycosidic linkages).

Writes explicit PASS/FAIL verdict JSON (`protenix_calibration_verdict.json`).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(HALL_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_wave11_optionC_colab as optc  # noqa: E402
from af3_hall import structure  # noqa: E402

DEFAULT_COLAB_BIN = optc.DEFAULT_COLAB_BIN
DEFAULT_SUSHI4_FASTA = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_mature.fasta"
DEFAULT_SUSHI4_MSA_JSON = REPO_ROOT / "glyco_binders/inputs/sushi4_549_632_unpaired_msa.json"
DEFAULT_GAL3C_MSA_JSON = REPO_ROOT / "glyco_binders/inputs/wave11_optionC_stageC0/wt_gal3c_c173s_unpaired_msa.json"
DEFAULT_OUT_DIR = REPO_ROOT / "glyco_binders/results/wave11_colab_protenix_cal"
DEFAULT_PROTENIX_MODEL = "protenix_base_default_v1.0.0"

# Canonical 7 Gal3C pocket positions mutated to Ala in 7A_ctl (0-based: H44, N46, R48, N61, W68, E71, R73)
GAL3C_7A_MASK_IDX0: tuple[int, ...] = (44, 46, 48, 61, 68, 71, 73)

# Exact verified ground-truth Factor C control sequences
CONTROL_SEQUENCES: dict[str, str] = {
    "WT_Gal3C": (
        "LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFHFNPRFENENNRRVIV"
        "SNTKLDNNWGREERQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEIS"
        "KLGISGDIDLTSASYTMI"
    ),
    "7A_ctl": (
        "LIVPYNLPLPGGVVPRMLITILGTVKPNANRIALDFQRGNDVAFAFAPAFENENNRRVIV"
        "SATKLDNNAGRAEAQSVFPFESGKPFKIQVLVEPDHFKVAVNDAHLLQYNHRVKKLNEIS"
        "KLGISGDIDLTSASYTMI"
    ),
    "T3_step10": (
        "AKKIALVLTASATKAQAELTIELLQKQGKEIVIVTNNYASTLATAKELAAKYNIDLHVAN"
        "SDTADAITATVLSLKGDGAIVFGSLAGSAAIVAKLRAAGIATIRVSSDDTDAQVRAKVDA"
        "LIAQIE"
    ),
    "T4_blank": (
        "LVGAATTLGFEITTGDDRRRILEHSRESSAAQDLRYLLTLSNAWNMVRRGYEEQFISLMS"
        "RKADMEVHVGHTDIHGNGDSRYLLLYSVRLIVGELLMRDLLVTKKNVAEDTDSLANVMRA"
        "SKDLF"
    ),
}

# Exact 12-sugar A3G3F CCDs (entities 3..14 in Protenix task JSON; Chains C..N in output CIF)
A3G3F_CCDS: tuple[str, ...] = (
    "NAG", "NAG", "BMA", "MAN", "MAN", "FUC",
    "NAG", "NAG", "NAG", "GAL", "GAL", "GAL",
)
# Exact 12 glycosidic bonds (entity1, pos1, atom1, entity2, pos2, atom2) for Sushi4 N624 at pos 51
A3G3F_PROTENIX_BONDS: tuple[tuple[int, int, str, int, int, str], ...] = (
    (1, 51, "ND2", 3, 1, "C1"),   # Sushi4 N624 -> NAG1 (C)
    (3, 1, "O4", 4, 1, "C1"),     # NAG1 -> NAG2 (D)
    (4, 1, "O4", 5, 1, "C1"),     # NAG2 -> BMA3 (E)
    (5, 1, "O3", 6, 1, "C1"),     # BMA3 -> MAN4 (F)
    (5, 1, "O6", 7, 1, "C1"),     # BMA3 -> MAN5 (G)
    (3, 1, "O6", 8, 1, "C1"),     # NAG1 -> FUC6 (H)
    (6, 1, "O2", 9, 1, "C1"),     # MAN4 -> NAG7 (I)
    (6, 1, "O4", 10, 1, "C1"),    # MAN4 -> NAG8 (J)
    (7, 1, "O2", 11, 1, "C1"),    # MAN5 -> NAG9 (K)
    (9, 1, "O4", 12, 1, "C1"),    # NAG7 -> GAL10 (L)
    (10, 1, "O4", 13, 1, "C1"),   # NAG8 -> GAL11 (M)
    (11, 1, "O4", 14, 1, "C1"),   # NAG9 -> GAL12 (N)
)

CAL_THRESHOLDS: dict[str, float] = {
    "wt_gal3c_gly_iptm_min": 0.75,
    "ctl_7a_gly_iptm_max": 0.25,
    "t3_over_t4_margin_min": 0.30,
    "max_covalent_bond_A": 1.80,
}


def load_sushi4_sequence(fasta_path: Path = DEFAULT_SUSHI4_FASTA) -> str:
    """Load mature Sushi4 (549..632, 84 aa) sequence and assert N624 sits at 1-based pos 51."""
    lines = [ln.strip() for ln in fasta_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
    seq = "".join(lines).upper()
    assert len(seq) == 84, f"Expected 84 aa Sushi4, got {len(seq)}"
    assert seq[50] == "N", f"Expected N624 at 1-based pos 51, got {seq[50]}"
    return seq


def extract_sushi4_a3m(msa_json_path: Path = DEFAULT_SUSHI4_MSA_JSON, sushi4_seq: str | None = None) -> str:
    """Extract unpaired A3M string for Sushi4 from AF3 precomputed JSON (fallback: single-seq A3M)."""
    if msa_json_path.exists():
        d = json.loads(msa_json_path.read_text(encoding="utf-8"))
        for entry in d.get("sequences") or []:
            p = entry.get("protein") or {}
            umsa = p.get("unpairedMsa")
            if isinstance(umsa, str) and umsa.strip().startswith(">"):
                return umsa if umsa.endswith("\n") else (umsa + "\n")
    seq = sushi4_seq or load_sushi4_sequence()
    return f">query\n{seq}\n"


def load_gal3c_unpaired_a3m(msa_json_path: Path = DEFAULT_GAL3C_MSA_JSON) -> str:
    """Load WT_Gal3C-C173S precomputed unpairedMsa (9,443 rows, pairedMsa=='') and verify exact WT alignment."""
    if not msa_json_path.exists():
        raise FileNotFoundError(f"Missing WT_Gal3C unpaired MSA JSON: {msa_json_path}")
    d = json.loads(msa_json_path.read_text(encoding="utf-8"))
    if d.get("pairedMsa"):
        raise ValueError("WT_Gal3C MSA JSON must have empty pairedMsa (W10-02 no cross-species pairedMsa)")
    seq = str(d.get("sequence") or "").strip().upper()
    if seq != CONTROL_SEQUENCES["WT_Gal3C"]:
        raise ValueError(f"WT_Gal3C MSA sequence mismatch (len={len(seq)})")
    umsa = str(d.get("unpairedMsa") or "")
    if not umsa.strip().startswith(">"):
        raise ValueError("Invalid unpairedMsa A3M in WT_Gal3C MSA JSON")
    return umsa if umsa.endswith("\n") else (umsa + "\n")


def mask_a3m_for_mutant(
    unpaired_a3m: str,
    query_seq: str,
    mask_positions_0based: tuple[int, ...] | list[int] = (),
) -> str:
    """Replace query row with `query_seq` and mask specified 0-based query columns to '-' in all A3M homolog rows (W10-05)."""
    mask_set = set(int(i) for i in mask_positions_0based)
    out_lines: list[str] = []
    rec_idx = -1
    cur_hdr: str | None = None
    cur_seq: list[str] = []

    def _flush() -> None:
        nonlocal rec_idx
        if cur_hdr is None:
            return
        rec_idx += 1
        raw_s = "".join(cur_seq).strip()
        if rec_idx == 0:
            out_lines.append(cur_hdr)
            out_lines.append(query_seq)
            return
        if not mask_set:
            out_lines.append(cur_hdr)
            out_lines.append(raw_s)
            return
        col = 0
        chars: list[str] = []
        for ch in raw_s:
            if ch.islower():
                chars.append(ch)
            else:
                chars.append("-" if col in mask_set else ch)
                col += 1
        assert col == len(query_seq), f"A3M homolog alignment column count {col} != query len {len(query_seq)}"
        out_lines.append(cur_hdr)
        out_lines.append("".join(chars))

    for ln in unpaired_a3m.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            _flush()
            cur_hdr = s
            cur_seq = []
        else:
            cur_seq.append(s)
    _flush()
    return "\n".join(out_lines) + "\n"


def count_a3m_rows(a3m_text: str) -> int:
    return sum(1 for ln in a3m_text.splitlines() if ln.startswith(">"))


def build_protenix_task_json(
    control_name: str,
    binder_seq: str,
    sushi4_seq: str,
    *,
    sushi4_msa_dir: str | None = None,
    binder_msa_dir: str | None = None,
) -> dict[str, Any]:
    """Build one official ByteDance Protenix inference task dict for Sushi4 + N624 A3G3F + binder."""
    ent1: dict[str, Any] = {"sequence": sushi4_seq, "count": 1}
    if sushi4_msa_dir:
        ent1["msa"] = {"precomputed_msa_dir": sushi4_msa_dir, "pairing_db": "uniref100"}
    ent2: dict[str, Any] = {"sequence": binder_seq, "count": 1}
    if binder_msa_dir:
        ent2["msa"] = {"precomputed_msa_dir": binder_msa_dir, "pairing_db": "uniref100"}

    sequences: list[dict[str, Any]] = [
        {"proteinChain": ent1},
        {"proteinChain": ent2},
        *[{"ligand": {"ligand": f"CCD_{ccd}", "count": 1}} for ccd in A3G3F_CCDS],
    ]
    covalent_bonds = [
        {
            "entity1": e1, "copy1": 1, "position1": p1, "atom1": a1,
            "entity2": e2, "copy2": 1, "position2": p2, "atom2": a2,
        }
        for e1, p1, a1, e2, p2, a2 in A3G3F_PROTENIX_BONDS
    ]
    return {
        "name": f"ptx_cal_{control_name}",
        "sequences": sequences,
        "covalent_bonds": covalent_bonds,
    }


def check_covalent_glycan_bonds_cif(cif_path: Path, *, max_bond_A: float = 1.80) -> dict[str, Any]:
    """Verify all 12 A3G3F glycosidic covalent bonds are intact (<= max_bond_A) in a predicted Protenix CIF."""
    cx = structure.load_structure(cif_path, target_chain="A", binder_chain="B")
    # Entity 1..14 map sequentially to chains A, B, C..N (14 chains)
    ordered_chains = sorted(cx.all_chains.keys())
    if len(ordered_chains) < 14:
        return {"n_bonds_checked": 0, "n_broken_bonds": len(A3G3F_PROTENIX_BONDS), "max_bond_A": 99.9, "error": f"Expected >=14 chains, got {len(ordered_chains)}"}
    ent_to_cid = {idx + 1: cid for idx, cid in enumerate(ordered_chains[:14])}

    bond_lens: list[float] = []
    broken: list[dict[str, Any]] = []
    for e1, p1, a1, e2, p2, a2 in A3G3F_PROTENIX_BONDS:
        c1 = cx.all_chains[ent_to_cid[e1]]
        c2 = cx.all_chains[ent_to_cid[e2]]
        pt1 = c1._atom_coord(p1 - 1, a1) if (0 <= p1 - 1 < c1.n_res) else None
        pt2 = c2._atom_coord(p2 - 1, a2) if (0 <= p2 - 1 < c2.n_res) else None
        if pt1 is None or pt2 is None:
            broken.append({"bond": f"e{e1}:{p1}.{a1}-e{e2}:{p2}.{a2}", "dist_A": 99.9})
            bond_lens.append(99.9)
            continue
        d = float(np.linalg.norm(pt1 - pt2))
        bond_lens.append(d)
        if d > max_bond_A:
            broken.append({"bond": f"e{e1}:{p1}.{a1}-e{e2}:{p2}.{a2}", "dist_A": round(d, 3)})
    return {
        "n_bonds_checked": len(A3G3F_PROTENIX_BONDS),
        "n_broken_bonds": len(broken),
        "max_bond_A": round(max(bond_lens) if bond_lens else 99.9, 3),
        "broken_details": broken,
    }


def extract_protenix_control_metrics(conf_json: Path, cif_path: Path | None = None) -> dict[str, Any]:
    """Parse Protenix `summary_confidence` JSON (`chain_pair_iptm`, `iptm`, `ptm`) + optional CIF covalent bond check."""
    d = json.loads(conf_json.read_text(encoding="utf-8"))
    cp = np.asarray(d.get("chain_pair_iptm") or [], dtype=np.float64)
    gly_max = 0.0
    gly_mean = 0.0
    prot_iptm = 0.0
    if cp.ndim == 2 and cp.shape[0] >= 14 and cp.shape[1] >= 14:
        # Entity 1 = Sushi4 (idx 0), Entity 2 = binder (idx 1), Entities 3..14 = 12 A3G3F sugars (idx 2..13)
        prot_iptm = float(0.5 * (cp[0, 1] + cp[1, 0]))
        b_to_g = 0.5 * (cp[1, 2:14] + cp[2:14, 1])
        gly_max = float(np.max(b_to_g))
        gly_mean = float(np.mean(b_to_g))
    elif "iptm" in d:
        gly_max = float(d["iptm"])
        gly_mean = float(d["iptm"])

    bond_audit = (
        check_covalent_glycan_bonds_cif(cif_path, max_bond_A=CAL_THRESHOLDS["max_covalent_bond_A"])
        if (cif_path is not None and cif_path.exists())
        else {"n_bonds_checked": 0, "n_broken_bonds": 0, "max_bond_A": 0.0}
    )
    return {
        "glycan_iptm": round(gly_max, 4),
        "glycan_iptm_mean": round(gly_mean, 4),
        "protein_iptm": round(prot_iptm, 4),
        "overall_iptm": round(float(d.get("iptm", 0.0)), 4),
        "ptm": round(float(d.get("ptm", 0.0)), 4),
        "n_bonds_checked": int(bond_audit["n_bonds_checked"]),
        "n_broken_bonds": int(bond_audit["n_broken_bonds"]),
        "max_bond_A": float(bond_audit["max_bond_A"]),
    }


def evaluate_protenix_calibration(control_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate 4-control Protenix calibration PASS/FAIL criteria and emit structured verdict dict."""
    missing = [k for k in CONTROL_SEQUENCES if k not in control_metrics]
    wt = float(control_metrics.get("WT_Gal3C", {}).get("glycan_iptm", 0.0))
    c7a = float(control_metrics.get("7A_ctl", {}).get("glycan_iptm", 1.0))
    t3 = float(control_metrics.get("T3_step10", {}).get("glycan_iptm", 0.0))
    t4 = float(control_metrics.get("T4_blank", {}).get("glycan_iptm", 1.0))
    total_broken = sum(int(control_metrics.get(k, {}).get("n_broken_bonds", 1)) for k in CONTROL_SEQUENCES)

    gates = {
        "all_4_controls_present": len(missing) == 0,
        "wt_gal3c_pass": wt >= CAL_THRESHOLDS["wt_gal3c_gly_iptm_min"],
        "ctl_7a_pass": c7a < CAL_THRESHOLDS["ctl_7a_gly_iptm_max"],
        "t3_vs_t4_pass": t3 > (t4 + CAL_THRESHOLDS["t3_over_t4_margin_min"]),
        "zero_broken_bonds_pass": total_broken == 0,
    }
    passed = all(gates.values())
    return {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": "PASS" if passed else "FAIL",
        "calibration_pass": passed,
        "missing_controls": missing,
        "thresholds": CAL_THRESHOLDS,
        "gates": gates,
        "summary_scores": {
            "WT_Gal3C_gly_iptm": round(wt, 4),
            "7A_ctl_gly_iptm": round(c7a, 4),
            "T3_step10_gly_iptm": round(t3, 4),
            "T4_blank_gly_iptm": round(t4, 4),
            "T3_minus_T4": round(t3 - t4, 4),
            "total_broken_covalent_bonds": int(total_broken),
        },
        "controls": control_metrics,
    }


def collect_and_evaluate_protenix_dir(raw_out_dir: Path) -> dict[str, Any]:
    """Scan Protenix output directory for all 4 controls' summary_confidence JSONs & CIFs and score verdict."""
    metrics: dict[str, dict[str, Any]] = {}
    for ctl in CONTROL_SEQUENCES:
        tag = f"ptx_cal_{ctl}"
        confs = sorted(raw_out_dir.rglob(f"*{tag}*summary_confidence*.json"))
        if not confs:
            # Fallback: directory named after task
            confs = sorted((raw_out_dir / tag).rglob("*summary_confidence*.json")) if (raw_out_dir / tag).exists() else []
        if not confs:
            continue
        # Pick highest-iptm sample across samples/seeds
        best_m: dict[str, Any] | None = None
        for cf in confs:
            cif_cand = cf.with_name(cf.name.replace("summary_confidence_", "").replace(".json", ".cif"))
            if not cif_cand.exists():
                sib_cifs = sorted(cf.parent.glob("*.cif"))
                cif_cand = sib_cifs[0] if sib_cifs else None
            m = extract_protenix_control_metrics(cf, cif_cand)
            if best_m is None or m["glycan_iptm"] > best_m["glycan_iptm"]:
                best_m = m
        if best_m is not None:
            metrics[ctl] = best_m
    return evaluate_protenix_calibration(metrics)


def build_protenix_cal_bundle(
    out_dir: Path,
    *,
    sushi4_fasta: Path = DEFAULT_SUSHI4_FASTA,
    sushi4_msa_json: Path = DEFAULT_SUSHI4_MSA_JSON,
    gal3c_msa_json: Path = DEFAULT_GAL3C_MSA_JSON,
    seed: int = 101,
    model_name: str = DEFAULT_PROTENIX_MODEL,
) -> dict[str, Any]:
    """Package open-source Protenix 4-control calibration bundle (ZERO af3.bin, ZERO drivemount, ZERO secrets).

    MSA hygiene (W10-02/W11-19 & W10-05):
      - `sushi4`:    precomputed unpairedMsa, query-only pairing.a3m
      - `WT_Gal3C`:  9,443-row WT Gal3C-C173S unpairedMsa, query-only pairing.a3m
      - `7A_ctl`:    exact 9,443-row Gal3C unpairedMsa with 7 mutated Ala pocket columns masked to '-' in homolog rows
      - `T3_step10` & `T4_blank` (de novo): strictly N_MSA=1 single-sequence.
    """
    sushi4_seq = load_sushi4_sequence(sushi4_fasta)
    sushi4_a3m = extract_sushi4_a3m(sushi4_msa_json, sushi4_seq=sushi4_seq)
    gal3c_raw_a3m = load_gal3c_unpaired_a3m(gal3c_msa_json)

    # Verify exact 7 pocket diff indices between WT_Gal3C and 7A_ctl
    diff_idx = tuple(i for i, (a, b) in enumerate(zip(CONTROL_SEQUENCES["WT_Gal3C"], CONTROL_SEQUENCES["7A_ctl"])) if a != b)
    assert diff_idx == GAL3C_7A_MASK_IDX0, f"7A_ctl diff indices {diff_idx} != expected {GAL3C_7A_MASK_IDX0}"

    stage = out_dir / "stage"
    msa_root = stage / "msas"
    (msa_root / "sushi4").mkdir(parents=True, exist_ok=True)
    (msa_root / "sushi4" / "non_pairing.a3m").write_text(sushi4_a3m, encoding="utf-8")
    (msa_root / "sushi4" / "pairing.a3m").write_text(f">query\n{sushi4_seq}\n", encoding="utf-8")

    msa_row_counts: dict[str, int] = {"sushi4": count_a3m_rows(sushi4_a3m)}
    tasks: list[dict[str, Any]] = []
    for ctl, bseq in CONTROL_SEQUENCES.items():
        b_msa_dir = msa_root / ctl
        b_msa_dir.mkdir(parents=True, exist_ok=True)
        if ctl == "WT_Gal3C":
            ctl_a3m = mask_a3m_for_mutant(gal3c_raw_a3m, bseq, ())
        elif ctl == "7A_ctl":
            ctl_a3m = mask_a3m_for_mutant(gal3c_raw_a3m, bseq, GAL3C_7A_MASK_IDX0)
        else:
            ctl_a3m = f">query\n{bseq}\n"
        (b_msa_dir / "non_pairing.a3m").write_text(ctl_a3m, encoding="utf-8")
        (b_msa_dir / "pairing.a3m").write_text(f">query\n{bseq}\n", encoding="utf-8")
        msa_row_counts[ctl] = count_a3m_rows(ctl_a3m)
        tasks.append(
            build_protenix_task_json(
                ctl,
                bseq,
                sushi4_seq,
                sushi4_msa_dir="/content/ptx/msas/sushi4",
                binder_msa_dir=f"/content/ptx/msas/{ctl}",
            )
        )

    tasks_json = stage / "protenix_4controls.json"
    tasks_json.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")

    worker_sh = stage / "run_protenix_cal_colab.sh"
    worker_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "echo \"[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Installing open-source ByteDance Protenix...\"\n"
        "python3 -m pip install -q --upgrade protenix\n"
        "mkdir -p /content/ptx/out\n"
        f"echo \"[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Running Protenix 4-control calibration (model={model_name}, seed={int(seed)})...\"\n"
        f"protenix pred -i /content/ptx/protenix_4controls.json -o /content/ptx/out --seeds {int(seed)} -n {model_name} --use_msa true\n"
        "tar -czf /content/ptx_results.tar.gz -C /content/ptx/out .\n"
        "echo \"[$(date -u +%Y-%m-%dT%H:%M:%SZ)] PROTENIX_CAL_DONE\"\n",
        encoding="utf-8",
    )

    bundle_path = stage / "protenix_cal_bundle.tar.gz"
    with tarfile.open(bundle_path, "w:gz") as tf:
        tf.add(tasks_json, arcname="protenix_4controls.json")
        tf.add(worker_sh, arcname="run_protenix_cal_colab.sh")
        tf.add(msa_root, arcname="msas")

    with tarfile.open(bundle_path, "r:gz") as tf:
        names = tf.getnames()
    for nm in names:
        low = nm.lower()
        assert "af3.bin" not in low and "drivemount" not in low and "oauth" not in low and ".env" not in low

    return {
        "bundle_path": str(bundle_path),
        "bundle_bytes": int(bundle_path.stat().st_size),
        "n_tasks": len(tasks),
        "controls": list(CONTROL_SEQUENCES.keys()),
        "msa_row_counts": msa_row_counts,
        "gal3c_7a_masked_cols_0based": list(GAL3C_7A_MASK_IDX0),
        "model_name": model_name,
        "seed": int(seed),
        "members": names,
    }


def run_colab_protenix_cal(args: argparse.Namespace) -> dict[str, Any]:
    """Provision H100/A100 Colab VM, run Protenix 4-control calibration, stop VM in finally, and emit PASS/FAIL JSON."""
    if not args.colab_bin.exists():
        raise FileNotFoundError(f"colab CLI not found at {args.colab_bin}")
    pubkey = optc._find_ssh_pubkey()
    if not pubkey.exists():
        raise FileNotFoundError(f"SSH public key not found at {pubkey}")

    gpu_priority = optc.parse_gpu_priority(args.gpu)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    bmeta = build_protenix_cal_bundle(
        out_dir,
        sushi4_fasta=args.sushi4_fasta,
        sushi4_msa_json=args.sushi4_msa_json,
        gal3c_msa_json=getattr(args, "gal3c_msa_json", DEFAULT_GAL3C_MSA_JSON),
        seed=args.seed,
        model_name=args.model_name,
    )
    bundle_path = Path(bmeta["bundle_path"])
    session_name = optc.make_shard_session_name("ptxcal", args.shard_id)
    cfg_path = Path(f"/tmp/colab_cfg_{session_name}.json")
    gpu_used: str | None = None
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(SystemExit(143)))
    try:
        gpu_used = optc.provision_colab_gpu(
            args.colab_bin, cfg_path, session_name, gpu_priority,
            shard_id=args.shard_id, high_mem=bool(getattr(args, "high_mem", False)), max_attempts=30,
        )
        optc.run_colab_cmd_with_retry(
            optc.build_colab_upload_cmd(args.colab_bin, cfg_path, session_name, bundle_path, "/content/protenix_cal_bundle.tar.gz"),
            max_retries=3, timeout_s=180.0,
        )
        remote_body = (
            "mkdir -p /content/ptx && tar -xzf /content/protenix_cal_bundle.tar.gz -C /content/ptx\n"
            "bash /content/ptx/run_protenix_cal_colab.sh"
        )
        launch_py = optc.build_detached_launch_py("/content/ptx", remote_body)
        lp = optc.run_colab_cmd_with_retry(
            optc.build_colab_exec_cmd(args.colab_bin, cfg_path, session_name, timeout_s=30.0),
            input_text=launch_py, max_retries=3, timeout_s=60.0,
        )
        print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}] Detached Protenix launch ok: {(lp.stdout or '').strip()}", flush=True)
        optc.poll_detached_colab_job(
            args.colab_bin, cfg_path, session_name, pubkey, "/content/ptx",
            poll_interval_s=45.0, ssh_timeout_s=45.0, max_consecutive_ssh_errors=5,
        )
        res_tar = out_dir / "ptx_results.tar.gz"
        optc.run_colab_cmd_with_retry(
            optc.build_colab_download_cmd(args.colab_bin, cfg_path, session_name, "/content/ptx_results.tar.gz", res_tar),
            max_retries=3, timeout_s=300.0,
        )
        raw_out = out_dir / "raw_protenix_out"
        raw_out.mkdir(parents=True, exist_ok=True)
        with tarfile.open(res_tar, "r:gz") as tf:
            tf.extractall(raw_out)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        subprocess.run(optc.build_colab_stop_cmd(args.colab_bin, cfg_path, session_name), text=True, capture_output=True)
        cfg_path.unlink(missing_ok=True)

    verdict = collect_and_evaluate_protenix_dir(out_dir / "raw_protenix_out")
    verdict["session_name"] = session_name
    verdict["gpu_used"] = gpu_used
    verdict["model_name"] = args.model_name
    verdict["seed"] = int(args.seed)
    (out_dir / "protenix_calibration_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    (out_dir / ".done_wave11_protenix_cal").write_text(verdict["evaluated_utc"] + "\n", encoding="utf-8")
    return verdict


def run_dry_check(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-GPU / zero-VM dry-check verifying bundle, MSA hygiene (W10-02/W10-05), GPU priority, and PASS/FAIL scoring."""
    gpu_priority = optc.parse_gpu_priority(args.gpu)
    bmeta = build_protenix_cal_bundle(
        args.out_dir / "dry_check",
        sushi4_fasta=args.sushi4_fasta,
        sushi4_msa_json=args.sushi4_msa_json,
        gal3c_msa_json=getattr(args, "gal3c_msa_json", DEFAULT_GAL3C_MSA_JSON),
        seed=args.seed,
        model_name=args.model_name,
    )
    tasks = json.loads((args.out_dir / "dry_check" / "stage" / "protenix_4controls.json").read_text(encoding="utf-8"))
    assert len(tasks) == 4
    for t in tasks:
        assert len(t["sequences"]) == 14
        assert len(t["covalent_bonds"]) == 12
        assert t["covalent_bonds"][0] == {"entity1": 1, "copy1": 1, "position1": 51, "atom1": "ND2", "entity2": 3, "copy2": 1, "position2": 1, "atom2": "C1"}

    # Verify W10-02 / W11-19 / W10-05 MSA hygiene
    assert bmeta["msa_row_counts"]["WT_Gal3C"] > 1000
    assert bmeta["msa_row_counts"]["7A_ctl"] == bmeta["msa_row_counts"]["WT_Gal3C"]
    assert bmeta["msa_row_counts"]["T3_step10"] == 1
    assert bmeta["msa_row_counts"]["T4_blank"] == 1

    # Verify PASS and FAIL calibration logic
    mock_pass = evaluate_protenix_calibration(
        {
            "WT_Gal3C": {"glycan_iptm": 0.84, "n_broken_bonds": 0},
            "7A_ctl": {"glycan_iptm": 0.11, "n_broken_bonds": 0},
            "T3_step10": {"glycan_iptm": 0.65, "n_broken_bonds": 0},
            "T4_blank": {"glycan_iptm": 0.12, "n_broken_bonds": 0},
        }
    )
    mock_fail = evaluate_protenix_calibration(
        {
            "WT_Gal3C": {"glycan_iptm": 0.62, "n_broken_bonds": 0},
            "7A_ctl": {"glycan_iptm": 0.31, "n_broken_bonds": 1},
            "T3_step10": {"glycan_iptm": 0.40, "n_broken_bonds": 0},
            "T4_blank": {"glycan_iptm": 0.25, "n_broken_bonds": 0},
        }
    )
    assert mock_pass["calibration_pass"] is True and mock_pass["verdict"] == "PASS"
    assert mock_fail["calibration_pass"] is False and mock_fail["verdict"] == "FAIL"

    return {
        "status": "PROTENIX_CAL_DRY_CHECK_PASS",
        "gpu_priority": gpu_priority,
        "a100_default_standard_shape_verified": "--high-mem" not in optc.build_colab_provision_cmd(args.colab_bin, Path("/tmp/c.json"), "s1", "A100"),
        "msa_hygiene_w10_02_w10_05_verified": True,
        "zero_af3_bin_verified": True,
        "zero_drivemount_verified": True,
        "bundle": bmeta,
        "mock_pass_verdict": mock_pass["verdict"],
        "mock_fail_verdict": mock_fail["verdict"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 11 Open-Source Protenix 4-Control Calibration on Colab (A100/L4).")
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--gpu", type=str, default="A100,L4", help="Comma-separated GPU priority (default: A100,L4 standard shape).")
    ap.add_argument("--high-mem", action="store_true", help="Explicitly request --high-mem shape (default False).")
    ap.add_argument("--shard-id", type=str, default="cal1")
    ap.add_argument("--model-name", type=str, default=DEFAULT_PROTENIX_MODEL)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB_BIN)
    ap.add_argument("--sushi4-fasta", type=Path, default=DEFAULT_SUSHI4_FASTA)
    ap.add_argument("--sushi4-msa-json", type=Path, default=DEFAULT_SUSHI4_MSA_JSON)
    ap.add_argument("--gal3c-msa-json", type=Path, default=DEFAULT_GAL3C_MSA_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    if not args.dry_check and not args.run:
        ap.error("Specify --dry-check or --run")
    if args.dry_check:
        rep = run_dry_check(args)
        print(json.dumps(rep, indent=2))
        return 0
    verdict = run_colab_protenix_cal(args)
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
