#!/usr/bin/env python3
"""Autonomous Binary-Search Linker Sweet-Spot Controller (`1 binder per AF3 GPU`).

Replaces brute-force linker grid sweeps with per-binder binary search (`min_len=2`,
`max_len=18`, always starting at `L=8` aa):
  - Runs `--max-parallel` binders concurrently (defaults to count of live AF3-capable
    Colab GPUs in `colab_pool_status.json`, e.g. 3 for `1x A100 + 2x L4`).
  - Submits 1 single-item AF3 JSON (`1` seed `101`, `priority="high"`) at a time per
    active binder (`pool_queue/pending/`).
  - On completion, syncs CIF to `work`, runs `relax_before_score.py` +
    `score_optA_holo_a3g3f.py --probe-json ... --relax` on `work`, and evaluates:
      * 3/3 Gal engaged, ch_pi >= 3, o4_hbond_ok, 0 broken glycan bonds, 0 severe clashes
      * tip_splay_A <= 4.0, c3_perm_rmsd_A <= 2.5, expected stalk orientation,
        stalk_plddt_min >= 80, stalk_helix_frac_min >= 0.85,
        (stalk_ipsae_min >= 0.50 or stalk_ipsae_pae_only_min >= 0.65),
        stalk_mean_pae_max_A <= 5.0.
  - Immediately renders the sweet-spot relaxed CIF to PyMOL `.pse` on `work`, saves it
    directly on `<CONTROL_HOST>` under `glyco_binders/results/linker_sweetspot_pses_2026-12-01/`
    (only delivering to Mac via `scripts/ops.py deliver` if `--deliver-mac` is passed),
    updates `summary.tsv` + `status.json`, and advances that concurrency slot to the
    next binder in the queue.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import logging
import queue
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_THIS_FILE = Path(__file__).resolve()
GLYCO_SCRIPTS_DIR = _THIS_FILE.parent
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else GLYCO_SCRIPTS_DIR
HALL_DIR = REPO_ROOT / "scripts" / "hallucination"
for _p in (str(HALL_DIR), str(GLYCO_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_pool_manager as cpm  # noqa: E402
import run_linker_sweetspot_sweep as lss  # noqa: E402
import run_optA_wt_upgraded_stalks as opta  # noqa: E402
import run_wave14b_5state_counterscreen as cs5  # noqa: E402
import run_wave14b_trivalent_designs as w14b  # noqa: E402
import run_wave16_denovo_gal3_mini_and_dual as w16  # noqa: E402
import run_wave16b_16a_homotrimer_multiseed as w16b  # noqa: E402
import run_wave16b_wt_n174_homotrimer as w16b_wt  # noqa: E402
import score_optA_holo_a3g3f as opta_sc  # noqa: E402

LOGGER = logging.getLogger("linker_bisect")

DEFAULT_RUN_DIR = REPO_ROOT / "glyco_binders" / "runs" / "linker_bisect"
DEFAULT_QUEUE_DIR = REPO_ROOT / "glyco_binders" / "runs" / "wave15_multivalent_s4lock" / "pool_queue"
DEFAULT_POOL_STATUS_JSON = REPO_ROOT / "glyco_binders" / "logs" / "colab_pool_status.json"
DEFAULT_PSE_DIR = REPO_ROOT / "glyco_binders" / "results" / "linker_sweetspot_pses_2026-12-01"
DEFAULT_MCMC6H_STALK_JSON = (
    REPO_ROOT
    / "glyco_binders"
    / "runs"
    / "mini_gal3_v2"
    / "step_a_stalk_af3_inputs"
    / "mg3v2_step_a_stalks_5_6h"
    / "cctri6h_mcmc1_step_a_stalk_3x_s101.json"
)

WORK_HOST = "work"
WORK_REPO_ROOT = Path("<DATA_ROOT>/protein-design")
WORK_AFHALL_PY = "<DATA_ROOT>/miniforge3/envs/afhall/bin/python"
WORK_PYMOL_PY = "<DATA_ROOT>/miniforge3/envs/pymol/bin/python"
MAC_DELIVER_SUBDIR = "results/linker_sweetspot_pses_2026-12-01"

MIN_LINKER_LEN = 2
MAX_LINKER_LEN = 18
START_LINKER_LEN = 8
SEED_SINGLE = 101
COLAB_WATERFALL: tuple[str, ...] = ("A100", "L4")
PRIORITY_SCORE = 330

BISECT_PASS_GATES: dict[str, float] = {
    "tip_splay_max_A": 4.0,
    "c3_perm_rmsd_max_A": 2.5,
    "stalk_ipsae_min": 0.50,
    "stalk_ipsae_pae_only_min": 0.65,
    "stalk_mean_pae_max_A": 5.0,
    "stalk_plddt_min": 80.0,
    "stalk_helix_frac_min": 0.85,
}

# Exact 6-binder ordered queue: (binder_key, head_id, stalk_id, topology)
BINDER_STALK_QUEUE: tuple[tuple[str, str, str, str], ...] = (
    ("mini104_hbnet5h", "104_m01", "hbnet_cctri_5h_n18", "head_n_stalk_c"),
    ("mini104_5izs", "104_m01", "boyken_5izs_5l6hc3_1", "head_n_stalk_c"),
    ("gal3c_wt_5izs", "gal3c_wt", "boyken_5izs_5l6hc3_1", "head_n_stalk_c"),
    ("mini104_mcmc5h", "104_m01", "cctri5h_mcmc1", "head_n_stalk_c"),
    ("gal3c_wt_hbnet5h", "gal3c_wt", "hbnet_cctri_5h_n18", "head_n_stalk_c"),
    ("mini104_mcmc6h", "104_m01", "cctri6h_mcmc1", "head_n_stalk_c"),
)

SUMMARY_TSV_FIELDS: tuple[str, ...] = (
    "binder_key",
    "head_id",
    "stalk_id",
    "topology",
    "linker_len_aa",
    "cand_id",
    "job_id",
    "bisect_step",
    "bisect_pass",
    "sweet_spot_L",
    "outcome",
    "intact",
    "pos_pass",
    "n_gals_engaged",
    "ch_pi_trp_tyr_gal",
    "o4_hbond_ok",
    "full_bare_clash_3A",
    "severe_clashes_18A",
    "tip_splay_A",
    "c3_perm_rmsd_A",
    "stalk_ipsae_min",
    "stalk_ipsae_pae_only_min",
    "stalk_mean_pae_max_A",
    "stalk_plddt_min",
    "stalk_helix_frac_min",
    "stalk_orientation_obs",
    "ranking_score",
    "gal_iptm_mean",
    "reject_reasons",
    "pse_path",
    "updated_utc",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def make_gs_linker(length: int) -> str:
    """Return a flexible GS-rich linker of exact `length` aa (`0 Cys / 0 Pro / 0 sequon`)."""
    n = int(length)
    if n < 1:
        raise ValueError(f"Linker length must be >= 1, got {n}")
    if n in lss.GS_LINKERS:
        return lss.GS_LINKERS[n]
    seq = ("GGS" * ((n + 2) // 3))[:n]
    if len(seq) != n or not set(seq).issubset({"G", "S"}):
        raise ValueError(f"Invalid GS linker generated for len={n}: {seq!r}")
    return seq


def count_live_af3_gpus(status_json: Path = DEFAULT_POOL_STATUS_JSON, *, default: int = 3) -> int:
    """Count live AF3-capable GPUs (`A100`/`L4`/`G4` not running MD) in `colab_pool_status.json`."""
    p = Path(status_json)
    if not p.exists():
        return max(1, int(default))
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return max(1, int(default))
    count = 0
    for sl in data.get("active_slots") or []:
        tier = str(sl.get("gpu_tier") or "").upper()
        if tier not in ("A100", "L4", "G4"):
            continue
        jtype = str(sl.get("current_job_type") or "")
        if jtype == "md":
            continue
        if bool(sl.get("warm_af3")) or str(sl.get("state") or "") == "IDLE" or tier in ("A100", "L4"):
            count += 1
    return max(1, count) if count > 0 else max(1, int(default))


@dataclass
class BisectState:
    """Deterministic binary-search bracket state for one binder+stalk pair."""

    binder_key: str
    head_id: str
    stalk_id: str
    topology: str
    min_len: int = MIN_LINKER_LEN
    max_len: int = MAX_LINKER_LEN
    start_len: int = START_LINKER_LEN
    lo: int = field(init=False)
    hi: int = field(init=False)
    best_pass: int | None = None
    next_probe: int | None = field(init=False)
    done: bool = False
    outcome: str = "PENDING"
    history: list[dict[str, Any]] = field(default_factory=list)
    pse_path: str = ""

    def __post_init__(self) -> None:
        self.lo = self.min_len - 1
        self.hi = self.max_len + 1
        self.next_probe = self.start_len

    def tested_lengths(self) -> set[int]:
        return {int(h["linker_len_aa"]) for h in self.history}

    def record_result(self, length: int, passed: bool, meta: Mapping[str, Any] | None = None) -> int | None:
        """Update `(lo, hi, best_pass, next_probe, done, outcome)` from a scored probe."""
        llen = int(length)
        if not (self.min_len <= llen <= self.max_len):
            raise ValueError(f"Probe length {llen} outside [{self.min_len}, {self.max_len}]")
        entry = {
            "step": len(self.history) + 1,
            "linker_len_aa": llen,
            "passed": bool(passed),
            **(dict(meta) if meta else {}),
        }
        self.history.append(entry)

        if passed:
            self.best_pass = llen if self.best_pass is None else min(self.best_pass, llen)
            self.hi = min(self.hi, llen)
            if self.hi - self.lo <= 1:
                self.done = True
                self.outcome = "SWEETSPOT_FOUND"
                self.next_probe = None
                return None
            if self.lo == self.min_len - 1:
                cand = max(self.min_len, llen - 2)
            else:
                cand = (self.lo + self.hi) // 2
        else:
            self.lo = max(self.lo, llen)
            if self.lo >= self.max_len:
                self.done = True
                self.outcome = "ALL_FAILED" if self.best_pass is None else "SWEETSPOT_FOUND"
                self.next_probe = None
                return None
            if self.hi <= self.max_len and (self.hi - self.lo) <= 1:
                self.done = True
                self.outcome = "SWEETSPOT_FOUND"
                self.next_probe = None
                return None
            if self.hi == self.max_len + 1:
                cand = min(self.max_len, llen + 2)
            else:
                cand = (self.lo + self.hi) // 2

        tested = self.tested_lengths()
        if cand in tested:
            # Fallback to any untested integer strictly inside (lo, hi)
            open_cands = [x for x in range(max(self.min_len, self.lo + 1), min(self.max_len, self.hi - 1) + 1) if x not in tested]
            if not open_cands:
                self.done = True
                self.outcome = "SWEETSPOT_FOUND" if self.best_pass is not None else "ALL_FAILED"
                self.next_probe = None
                return None
            cand = open_cands[len(open_cands) // 2]

        self.next_probe = int(cand)
        return self.next_probe

    def to_dict(self) -> dict[str, Any]:
        return {
            "binder_key": self.binder_key,
            "head_id": self.head_id,
            "stalk_id": self.stalk_id,
            "topology": self.topology,
            "min_len": self.min_len,
            "max_len": self.max_len,
            "lo": self.lo,
            "hi": self.hi,
            "best_pass": self.best_pass,
            "next_probe": self.next_probe,
            "done": self.done,
            "outcome": self.outcome,
            "pse_path": self.pse_path,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BisectState":
        st = cls(
            binder_key=str(raw["binder_key"]),
            head_id=str(raw["head_id"]),
            stalk_id=str(raw["stalk_id"]),
            topology=str(raw["topology"]),
            min_len=int(raw.get("min_len", MIN_LINKER_LEN)),
            max_len=int(raw.get("max_len", MAX_LINKER_LEN)),
            start_len=int(raw.get("start_len", START_LINKER_LEN)),
        )
        st.lo = int(raw.get("lo", st.lo))
        st.hi = int(raw.get("hi", st.hi))
        bp = raw.get("best_pass")
        st.best_pass = int(bp) if bp is not None else None
        np_val = raw.get("next_probe")
        st.next_probe = int(np_val) if np_val is not None else None
        st.done = bool(raw.get("done", False))
        st.outcome = str(raw.get("outcome", "PENDING"))
        st.pse_path = str(raw.get("pse_path", ""))
        st.history = [dict(h) for h in (raw.get("history") or [])]
        return st


def evaluate_bisect_pass(
    row: Mapping[str, Any],
    *,
    expected_orientation: str,
    gates: Mapping[str, float] = BISECT_PASS_GATES,
) -> tuple[bool, list[str]]:
    """Evaluate exact binary-search PASS criteria from scored probe row."""
    reasons: list[str] = []
    if not bool(row.get("intact", False)):
        reasons.append("broken_glycan_bonds")
    if not bool(row.get("pos_pass", False)):
        if int(row.get("n_gals_engaged") or 0) < 3:
            reasons.append(f"n_gals_engaged={row.get('n_gals_engaged')}<3")
        if int(row.get("ch_pi_trp_tyr_gal") or 0) < 3:
            reasons.append(f"ch_pi_trp_tyr_gal={row.get('ch_pi_trp_tyr_gal')}<3")
        if not bool(row.get("o4_hbond_ok", False)):
            reasons.append("o4_hbond_ok=False")
        if int(row.get("full_bare_clash_3A") or 0) > 0:
            reasons.append(f"full_bare_clash_3A={row.get('full_bare_clash_3A')}>0")
        if int(row.get("severe_clashes_18A") or 0) > 0:
            reasons.append(f"severe_clashes_18A={row.get('severe_clashes_18A')}>0")
        if not reasons:
            reasons.append(str(row.get("reject_reasons") or "pos_pass=False"))
    if int(row.get("severe_clashes_18A") or 0) > 0:
        tag = f"severe_clashes_18A={row.get('severe_clashes_18A')}>0"
        if tag not in reasons:
            reasons.append(tag)

    obs_orient = str(row.get("stalk_orientation_obs") or "")
    if obs_orient != str(expected_orientation):
        reasons.append(f"stalk_orientation={obs_orient}!={expected_orientation}")

    tip_splay = float(row.get("tip_splay_A") if row.get("tip_splay_A") not in ("", None) else 99.9)
    if tip_splay > float(gates["tip_splay_max_A"]):
        reasons.append(f"tip_splay_A={tip_splay:.3f}>{gates['tip_splay_max_A']}")

    c3_perm = float(row.get("c3_perm_rmsd_A") if row.get("c3_perm_rmsd_A") not in ("", None) else 99.9)
    if c3_perm > float(gates["c3_perm_rmsd_max_A"]):
        reasons.append(f"c3_perm_rmsd_A={c3_perm:.3f}>{gates['c3_perm_rmsd_max_A']}")

    ipsae = float(row.get("stalk_ipsae_min") if row.get("stalk_ipsae_min") not in ("", None) else 0.0)
    pae_only = float(
        row.get("stalk_ipsae_pae_only_min") if row.get("stalk_ipsae_pae_only_min") not in ("", None) else 0.0
    )
    if not (ipsae >= float(gates["stalk_ipsae_min"]) or pae_only >= float(gates["stalk_ipsae_pae_only_min"])):
        reasons.append(
            f"stalk_conf(ipsae={ipsae:.3f}<{gates['stalk_ipsae_min']},pae_only={pae_only:.3f}<{gates['stalk_ipsae_pae_only_min']})"
        )

    mean_pae = float(
        row.get("stalk_mean_pae_max_A") if row.get("stalk_mean_pae_max_A") not in ("", None) else 99.9
    )
    if mean_pae > float(gates["stalk_mean_pae_max_A"]):
        reasons.append(f"stalk_mean_pae_max={mean_pae:.2f}>{gates['stalk_mean_pae_max_A']}")

    plddt_min = float(row.get("stalk_plddt_min") if row.get("stalk_plddt_min") not in ("", None) else 0.0)
    if plddt_min < float(gates["stalk_plddt_min"]):
        reasons.append(f"stalk_plddt_min={plddt_min:.2f}<{gates['stalk_plddt_min']}")

    hfrac_min = float(row.get("stalk_helix_frac_min") if row.get("stalk_helix_frac_min") not in ("", None) else 0.0)
    if hfrac_min < float(gates["stalk_helix_frac_min"]):
        reasons.append(f"stalk_helix_frac_min={hfrac_min:.3f}<{gates['stalk_helix_frac_min']}")

    return len(reasons) == 0, reasons


def load_bisect_resources(
    *,
    prod_dir: Path = w16b.DEFAULT_PROD_DIR,
    mcmc_json: Path = opta.DEFAULT_MCMC_STALK_JSON,
    mcmc6h_json: Path = DEFAULT_MCMC6H_STALK_JSON,
    full_bare_cif: Path | None = None,
) -> dict[str, Any]:
    """Load verified head sequences, stalk sequences (including 6-heptad MCMC), and N624 target info."""
    head_seqs = lss._load_head_sequences(prod_dir)
    stalk_map = {sid: sseq for sid, _topo, sseq in opta.get_stalk_specs(mcmc_json)}
    data_6h = json.loads(Path(mcmc6h_json).read_text(encoding="utf-8"))
    seq_6h = str(data_6h["sequences"][0]["protein"]["sequence"]).strip().upper()
    if len(seq_6h) != 47:
        raise ValueError(f"Expected 47-aa cctri6h_mcmc1 sequence, got len={len(seq_6h)}")
    hyg_6h = w16.check_wave16_sequence_hygiene(seq_6h, label="stalk_cctri6h_mcmc1")
    if not hyg_6h["hygiene_ok"]:
        raise ValueError(f"cctri6h_mcmc1 failed 0/0/0 hygiene: {hyg_6h}")
    stalk_map["cctri6h_mcmc1"] = seq_6h

    n624_info = w14b.load_verified_s4s5_8ser_target(full_bare_cif=full_bare_cif)
    if len(str(n624_info["target_seq"])) != 178:
        raise ValueError(f"Unexpected N624 target_seq len={len(str(n624_info['target_seq']))}")
    return {
        "head_seqs": head_seqs,
        "stalk_map": stalk_map,
        "n624_info": n624_info,
    }


def build_probe_construct_and_json(
    *,
    binder_key: str,
    head_id: str,
    stalk_id: str,
    topology: str,
    linker_len_aa: int,
    resources: Mapping[str, Any],
    run_dir: Path,
    gal3_msa_json: Path = w16.DEFAULT_GAL3_MSA_JSON,
    seed: int = SEED_SINGLE,
) -> dict[str, Any]:
    """Build construct metadata + single-item AF3 input JSON for `(binder_key, linker_len_aa)`."""
    head_seq = str(resources["head_seqs"][head_id])
    stalk_seq = str(resources["stalk_map"][stalk_id])
    linker_seq = make_gs_linker(linker_len_aa)
    is_full_gal3c = head_id == "gal3c_wt"

    if topology == "head_n_stalk_c":
        prefix_seq = ""
        suffix_seq = linker_seq + stalk_seq
        full_seq = head_seq + suffix_seq
        free_end = "stalk_c_term"
    elif topology == "stalk_n_head_c":
        prefix_seq = stalk_seq + linker_seq
        suffix_seq = ""
        full_seq = prefix_seq + head_seq
        free_end = "head_c_term"
    else:
        raise ValueError(f"Unsupported topology {topology!r}")

    cid = f"lb_{binder_key}_gs{int(linker_len_aa)}"
    s36_idx0 = w16._find_s36_start_in_seq(full_seq, gal3_mutant="WT")
    if s36_idx0 is None:
        raise ValueError(f"{cid}: WT S3-S6 motif missing in {full_seq}")
    w16b_wt.verify_wt_s36_pocket_motif(
        full_seq[s36_idx0 : s36_idx0 + w16.GAL3_S3_S6_LEN], label=f"{cid}_s36"
    )

    if is_full_gal3c:
        head_offset = len(prefix_seq)
        nat_pro = [head_offset + i + 1 for i, aa in enumerate(w14b.GAL3C_C173S_SEQ) if aa == "P"]
        msa_seq, unp_msa = opta._build_full_gal3c_wt_msa(
            prefix_seq=prefix_seq, suffix_seq=suffix_seq, gal3_msa_json=gal3_msa_json
        )
        if msa_seq != full_seq:
            raise ValueError(f"{cid}: MSA query sequence mismatch")
    else:
        nat_pro = [s36_idx0 + w16.GAL3_S3_S6_NATIVE_PRO_1BASED]
        unp_msa = w16._build_s36_block_diagonal_msa(
            full_seq=full_seq,
            s36_start_idx0=s36_idx0,
            gal3_mutant="WT",
            gal3_msa_json=gal3_msa_json,
        )

    hyg = w16.check_wave16_sequence_hygiene(full_seq, label=cid, native_pro_positions_1based=nat_pro)
    if not hyg["hygiene_ok"]:
        raise ValueError(f"{cid}: hygiene failed: {hyg}")
    if "HHHH" in full_seq:
        raise ValueError(f"{cid}: His-tag found")

    cand: dict[str, Any] = {
        "cand_id": cid,
        "binder_key": binder_key,
        "head_id": head_id,
        "stalk_id": stalk_id,
        "head_len": len(head_seq),
        "stalk_len": len(stalk_seq),
        "topology": topology,
        "free_distal_end": free_end,
        "linker_len_aa": int(linker_len_aa),
        "linker_seq": linker_seq,
        "subunit_len": len(full_seq),
        "sequence": full_seq,
        "hygiene": hyg,
        "binder_chains": [
            {"chain_id": ch, "sequence": full_seq, "unpairedMsa": unp_msa, "pairedMsa": "", "templates": []}
            for ch in ("B", "C", "D")
        ],
    }
    w16b_wt._assert_clean_wt_construct(cand)

    job_id = f"{cid}_s{int(seed)}"
    jname = f"{cid}_pos_n624_a3g3f_s{int(seed)}"
    in_dir = Path(run_dir) / "inputs" / job_id
    out_dir = Path(run_dir) / "af3_out_colab" / job_id
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = cs5.build_counterscreen_state_af3_json(
        name=jname,
        target_info=resources["n624_info"],
        binder_chains=cand["binder_chains"],
        glycoform_key="A3G3F",
        n_ca2_ions=0,
        seed=int(seed),
    )
    af3_json_path = in_dir / f"{jname}.json"
    af3_json_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")

    # Strip heavy MSA strings from cand metadata saved to probe JSONs
    cand_meta = {k: v for k, v in cand.items() if k != "binder_chains"}
    n_tokens = len(str(resources["n624_info"]["target_seq"])) + 12 + 3 * len(full_seq)
    buckets = [768, 1024] if n_tokens <= 1024 else [768, 1024, 1280]
    return {
        "job_id": job_id,
        "jname": jname,
        "seed": int(seed),
        "cand": cand_meta,
        "input_dir": in_dir,
        "output_dir": out_dir,
        "af3_json": af3_json_path,
        "buckets": buckets,
        "n_tokens": n_tokens,
    }


def enqueue_single_probe(probe: Mapping[str, Any], queue_dir: Path) -> Path:
    """Enqueue one single-item AF3 job into `pool_queue/pending/` with `high` priority."""
    spec = cpm.build_job_spec(
        job_id=str(probe["job_id"]),
        job_type="af3_validate",
        priority=PRIORITY_SCORE,
        gpu_waterfall=list(COLAB_WATERFALL),
        input_dir=Path(probe["input_dir"]),
        output_dir=Path(probe["output_dir"]),
        buckets=list(probe["buckets"]),
    )
    spec["human_label"] = f"Bisect {probe['cand']['binder_key']} L={probe['cand']['linker_len_aa']}aa"
    spec["explicit_gpu_waterfall"] = True
    return cpm.enqueue_job(Path(queue_dir), spec, overwrite=True)


def _pdir_has_af3_model(pdir: Path) -> bool:
    """Return True if AF3 prediction directory already contains a model CIF or ranking CSV."""
    if not pdir.is_dir():
        return False
    return any(pdir.glob("*_model.cif")) or (pdir / "ranking_scores.csv").exists()


def _maybe_extract_results_tar(out_dir: Path, job_id: str) -> None:
    """Safely extract `<job_id>_results.tar.gz` into `out_dir` if present."""
    tar_path = Path(out_dir) / f"{job_id}_results.tar.gz"
    if not tar_path.is_file():
        return
    with tarfile.open(tar_path, "r:gz") as tf:
        safe_members = []
        for member in tf.getmembers():
            parts = Path(member.name).parts
            if member.name.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe tar member path {member.name!r} in {tar_path}")
            safe_members.append(member)
        tf.extractall(out_dir, members=safe_members)


def resolve_existing_probe_status(
    probe: Mapping[str, Any],
    queue_dir: Path,
) -> tuple[str, dict[str, Any] | None]:
    """Check whether `probe` already has completed AF3 output or is already queued/running.

    Returns:
      - `("done", wait_result)` if AF3 output already exists locally in `af3_out_colab/`
        or `pool_queue/done/<job_id>.json` (skipping Colab submission + wait).
      - `("wait_only", None)` if `<job_id>.json` already exists in `pending/`, `running/`,
        `failed/`, or `cancelled/` (skipping re-enqueue).
      - `("enqueue", None)` otherwise.
    """
    job_id = str(probe["job_id"])
    qdir = Path(queue_dir)
    out_dir = Path(probe["output_dir"])
    val_dir = out_dir / "val_af3"
    pdir = w16b._find_pred_dir(val_dir, str(probe["jname"]))
    done_p = qdir / "done" / f"{job_id}.json"

    if not _pdir_has_af3_model(pdir) and (done_p.exists() or (out_dir / f"{job_id}_results.tar.gz").is_file()):
        try:
            _maybe_extract_results_tar(out_dir, job_id)
        except Exception as exc:
            LOGGER.warning("Failed to extract results tar for %s: %s", job_id, exc)

    if _pdir_has_af3_model(pdir):
        meta = (
            json.loads(done_p.read_text(encoding="utf-8"))
            if done_p.exists()
            else {"job_id": job_id, "source": "af3_out_colab"}
        )
        return "done", {"status": "done", "meta": meta}

    if done_p.exists():
        return "done", {"status": "done", "meta": json.loads(done_p.read_text(encoding="utf-8"))}

    for subdir in ("pending", "running", "failed", "cancelled"):
        if (qdir / subdir / f"{job_id}.json").exists():
            return "wait_only", None

    return "enqueue", None


def wait_for_colab_job(
    job_id: str,
    queue_dir: Path,
    *,
    poll_s: float = 10.0,
    timeout_s: float = 5400.0,
) -> dict[str, Any]:
    """Block (sleeping lightly) until `job_id` lands in `done/`, `failed/`, or `cancelled/`."""
    qdir = Path(queue_dir)
    done_p = qdir / "done" / f"{job_id}.json"
    fail_p = qdir / "failed" / f"{job_id}.json"
    canc_p = qdir / "cancelled" / f"{job_id}.json"
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if done_p.exists():
            return {"status": "done", "meta": json.loads(done_p.read_text(encoding="utf-8"))}
        if fail_p.exists():
            return {"status": "failed", "meta": json.loads(fail_p.read_text(encoding="utf-8"))}
        if canc_p.exists():
            return {"status": "cancelled", "meta": json.loads(canc_p.read_text(encoding="utf-8"))}
        time.sleep(float(poll_s))
    raise TimeoutError(f"Timed out waiting for Colab job {job_id} after {timeout_s}s")


def _to_work_path(local_path: Path) -> Path:
    rel = Path(local_path).resolve().relative_to(REPO_ROOT.resolve())
    return WORK_REPO_ROOT / rel


def sync_repo_to_work() -> None:
    """Sync local scripts/repo to `work` once at startup."""
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "ops.py"), "sync-server"], cwd=REPO_ROOT, check=True)


def score_probe_on_work(probe: Mapping[str, Any], run_dir: Path) -> dict[str, Any]:
    """Rsync AF3 output to `work`, run `relax_before_score` + `score_optA_holo_a3g3f --relax` on `work`, rsync back."""
    job_id = str(probe["job_id"])
    jname_lower = str(probe["jname"]).lower()
    in_dir = Path(probe["input_dir"])
    out_dir = Path(probe["output_dir"])
    val_dir = out_dir / "val_af3"
    pdir = w16b._find_pred_dir(val_dir, str(probe["jname"]))

    work_in_dir = _to_work_path(in_dir)
    work_out_dir = _to_work_path(out_dir)
    work_pdir = _to_work_path(pdir)
    work_af3_json = _to_work_path(Path(probe["af3_json"]))
    score_dir = Path(run_dir) / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    local_score_json = score_dir / f"{job_id}_score.json"
    work_score_json = _to_work_path(local_score_json)
    local_probe_json = score_dir / f"{job_id}_probe_spec.json"
    work_probe_json = _to_work_path(local_probe_json)

    local_probe_json.write_text(
        json.dumps(
            {
                "cand": probe["cand"],
                "seed": int(probe["seed"]),
                "af3_json": str(work_af3_json),
                "pred_dir": str(work_pdir),
                "out_json": str(work_score_json),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            WORK_HOST,
            f"mkdir -p {shlex.quote(str(work_in_dir))} {shlex.quote(str(work_out_dir))} {shlex.quote(str(work_score_json.parent))}",
        ],
        check=True,
    )
    subprocess.run(["rsync", "-a", f"{in_dir}/", f"{WORK_HOST}:{work_in_dir}/"], check=True)
    subprocess.run(["rsync", "-a", f"{out_dir}/", f"{WORK_HOST}:{work_out_dir}/"], check=True)
    subprocess.run(["rsync", "-a", str(local_probe_json), f"{WORK_HOST}:{work_probe_json}"], check=True)

    remote_cmd = (
        f"PYTHONPATH={shlex.quote(str(WORK_REPO_ROOT / 'scripts' / 'hallucination'))}:"
        f"{shlex.quote(str(WORK_REPO_ROOT / 'glyco_binders' / 'scripts'))} "
        f"{WORK_AFHALL_PY} {shlex.quote(str(WORK_REPO_ROOT / 'glyco_binders' / 'scripts' / 'score_optA_holo_a3g3f.py'))} "
        f"--probe-json {shlex.quote(str(work_probe_json))} --relax"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", WORK_HOST, remote_cmd], check=True)

    subprocess.run(["rsync", "-a", f"{WORK_HOST}:{work_score_json}", str(local_score_json)], check=True)
    subprocess.run(["rsync", "-a", f"{WORK_HOST}:{work_pdir}/", f"{pdir}/"], check=True)
    payload = json.loads(local_score_json.read_text(encoding="utf-8"))
    # Map work scored_cif back to local path if present
    scored_work = str(payload.get("detail", {}).get("scored_cif") or "")
    if scored_work.startswith(str(WORK_REPO_ROOT)):
        rel = Path(scored_work).relative_to(WORK_REPO_ROOT)
        payload["local_scored_cif"] = str(REPO_ROOT / rel)
    payload["work_scored_cif"] = scored_work
    return payload


def render_and_deliver_pse_on_work(
    *,
    binder_key: str,
    linker_len_aa: int,
    cand: Mapping[str, Any],
    score_payload: Mapping[str, Any],
    run_dir: Path,
    n624_resi: int,
    pse_dir: Path = DEFAULT_PSE_DIR,
    deliver_mac: bool = False,
) -> Path:
    """Render sweet-spot `.pse` on `work`, rsync to `<CONTROL_HOST>` `pse_dir` (and Mac only if `deliver_mac`)."""
    del run_dir
    work_cif = str(score_payload.get("work_scored_cif") or score_payload.get("detail", {}).get("scored_cif") or "")
    if not work_cif:
        raise ValueError(f"Missing scored CIF path in score_payload for {binder_key} L={linker_len_aa}")

    renders_dir = Path(pse_dir)
    renders_dir.mkdir(parents=True, exist_ok=True)
    local_pse = renders_dir / f"{binder_key}_gs{int(linker_len_aa)}_sweetspot.pse"
    work_pse = _to_work_path(local_pse)

    subprocess.run(
        ["ssh", "-o", "BatchMode=yes", WORK_HOST, f"mkdir -p {shlex.quote(str(work_pse.parent))}"],
        check=True,
    )
    render_cmd = (
        f"{WORK_PYMOL_PY} {shlex.quote(str(WORK_REPO_ROOT / 'glyco_binders' / 'scripts' / 'render_linker_sweetspot_pse.py'))} "
        f"--cif {shlex.quote(work_cif)} "
        f"--out-pse {shlex.quote(str(work_pse))} "
        f"--head-len {int(cand['head_len'])} "
        f"--linker-len {int(linker_len_aa)} "
        f"--stalk-len {int(cand['stalk_len'])} "
        f"--topology {shlex.quote(str(cand['topology']))} "
        f"--n624-resi {int(n624_resi)}"
    )
    subprocess.run(["ssh", "-o", "BatchMode=yes", WORK_HOST, render_cmd], check=True)
    subprocess.run(["rsync", "-a", f"{WORK_HOST}:{work_pse}", str(local_pse)], check=True)

    if deliver_mac:
        rel_pse = local_pse.resolve().relative_to(REPO_ROOT.resolve())
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "ops.py"), "deliver", str(rel_pse), "--subdir", MAC_DELIVER_SUBDIR],
            cwd=REPO_ROOT,
            check=True,
        )
    return local_pse


def _write_summary_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    lines: list[str] = ["\t".join(SUMMARY_TSV_FIELDS)]
    for r in rows:
        lines.append("\t".join(str(r.get(k, "")).replace("\t", " ").replace("\n", " ") for k in SUMMARY_TSV_FIELDS))
    _atomic_write_text(path, "\n".join(lines) + "\n")


def run_linker_bisect(
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
    queue_dir: Path = DEFAULT_QUEUE_DIR,
    pool_status_json: Path = DEFAULT_POOL_STATUS_JSON,
    pse_dir: Path = DEFAULT_PSE_DIR,
    deliver_mac: bool = False,
    max_parallel: int | None = None,
    binder_specs: Sequence[tuple[str, str, str, str]] = BINDER_STALK_QUEUE,
    min_len: int = MIN_LINKER_LEN,
    max_len: int = MAX_LINKER_LEN,
    start_len: int = START_LINKER_LEN,
    poll_s: float = 10.0,
    timeout_s: float = 5400.0,
    resume: bool = True,
    sync_repo_fn: Callable[[], None] = sync_repo_to_work,
    resources_fn: Callable[[], dict[str, Any]] | None = None,
    build_probe_fn: Callable[..., dict[str, Any]] | None = None,
    enqueue_fn: Callable[[Mapping[str, Any], Path], Path] = enqueue_single_probe,
    wait_job_fn: Callable[..., dict[str, Any]] = wait_for_colab_job,
    score_probe_fn: Callable[[Mapping[str, Any], Path], dict[str, Any]] = score_probe_on_work,
    render_deliver_fn: Callable[..., Path] = render_and_deliver_pse_on_work,
) -> dict[str, Any]:
    """Run autonomous parallel binary-search linker optimization across `binder_specs`."""
    run_dir = Path(run_dir)
    queue_dir = Path(queue_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    summary_tsv_path = run_dir / "summary.tsv"

    eff_parallel = int(max_parallel) if max_parallel is not None else count_live_af3_gpus(pool_status_json)
    eff_parallel = max(1, min(eff_parallel, len(binder_specs)))

    sync_repo_fn()
    res = resources_fn() if resources_fn is not None else load_bisect_resources()
    n624_resi = int(res["n624_info"]["n624_local_1based"])

    state_lock = threading.Lock()
    states: dict[str, BisectState] = {}
    tsv_rows: list[dict[str, Any]] = []
    prior_active_keys: set[str] = set()

    if resume and status_path.exists():
        try:
            saved = json.loads(status_path.read_text(encoding="utf-8"))
            for bkey, bdict in (saved.get("binders") or {}).items():
                states[bkey] = BisectState.from_dict(bdict)
            tsv_rows = list(saved.get("summary_rows") or [])
            prior_active_keys = set((saved.get("active_jobs") or {}).keys())
        except Exception as exc:
            LOGGER.warning("Could not resume from %s (%s); starting fresh", status_path, exc)
            states = {}
            tsv_rows = []
            prior_active_keys = set()

    for bkey, hid, sid, topo in binder_specs:
        if bkey not in states:
            states[bkey] = BisectState(
                binder_key=bkey,
                head_id=hid,
                stalk_id=sid,
                topology=topo,
                min_len=min_len,
                max_len=max_len,
                start_len=start_len,
            )

    active_jobs: dict[str, dict[str, Any]] = {}

    def _persist_locked() -> None:
        payload = {
            "updated_utc": _utc_now(),
            "run_dir": str(run_dir),
            "queue_dir": str(queue_dir),
            "max_parallel": eff_parallel,
            "n_binders_total": len(binder_specs),
            "n_binders_done": sum(1 for st in states.values() if st.done),
            "active_jobs": dict(active_jobs),
            "binders": {k: states[k].to_dict() for k, _, _, _ in binder_specs},
            "summary_rows": list(tsv_rows),
        }
        _atomic_write_text(status_path, json.dumps(payload, indent=2) + "\n")
        _write_summary_tsv(summary_tsv_path, tsv_rows)

    with state_lock:
        _persist_locked()

    work_q: queue.Queue[tuple[str, str, str, str]] = queue.Queue()
    undone_specs = [item for item in binder_specs if not states[item[0]].done]
    for item in undone_specs:
        if item[0] in prior_active_keys:
            work_q.put(item)
    for item in undone_specs:
        if item[0] not in prior_active_keys:
            work_q.put(item)

    def _build_probe(bkey: str, hid: str, sid: str, topo: str, llen: int) -> dict[str, Any]:
        if build_probe_fn is not None:
            return build_probe_fn(
                binder_key=bkey,
                head_id=hid,
                stalk_id=sid,
                topology=topo,
                linker_len_aa=llen,
                resources=res,
                run_dir=run_dir,
            )
        return build_probe_construct_and_json(
            binder_key=bkey,
            head_id=hid,
            stalk_id=sid,
            topology=topo,
            linker_len_aa=llen,
            resources=res,
            run_dir=run_dir,
        )

    def _worker() -> None:
        while True:
            try:
                bkey, hid, sid, topo = work_q.get_nowait()
            except queue.Empty:
                return
            try:
                st = states[bkey]
                expected_orient = str(opta_sc.STALK_META[sid]["expected_orientation"])
                last_passing_probe: dict[str, Any] | None = None
                last_passing_score: dict[str, Any] | None = None

                while not st.done and st.next_probe is not None:
                    llen = int(st.next_probe)
                    probe = _build_probe(bkey, hid, sid, topo, llen)
                    job_id = str(probe["job_id"])
                    with state_lock:
                        active_jobs[bkey] = {
                            "job_id": job_id,
                            "linker_len_aa": llen,
                            "started_utc": _utc_now(),
                        }
                        _persist_locked()

                    action, existing_wait_res = (
                        resolve_existing_probe_status(probe, queue_dir)
                        if resume
                        else ("enqueue", None)
                    )
                    if action == "done":
                        assert existing_wait_res is not None
                        LOGGER.info(
                            "[%s] Resuming completed AF3 output for L=%d aa (%s); skipping Colab submit",
                            bkey,
                            llen,
                            job_id,
                        )
                        wait_res = existing_wait_res
                    elif action == "wait_only":
                        LOGGER.info(
                            "[%s] Resuming existing queued/running job L=%d aa (%s); skipping re-enqueue",
                            bkey,
                            llen,
                            job_id,
                        )
                        wait_res = wait_job_fn(job_id, queue_dir, poll_s=poll_s, timeout_s=timeout_s)
                    else:
                        enqueue_fn(probe, queue_dir)
                        LOGGER.info("[%s] Enqueued L=%d aa (%s)", bkey, llen, job_id)
                        wait_res = wait_job_fn(job_id, queue_dir, poll_s=poll_s, timeout_s=timeout_s)
                    if str(wait_res.get("status")) != "done":
                        row: dict[str, Any] = {
                            "cand_id": probe["cand"]["cand_id"],
                            "intact": False,
                            "pos_pass": False,
                            "reject_reasons": f"COLAB_JOB_{str(wait_res.get('status')).upper()}",
                        }
                        score_payload: dict[str, Any] = {"row": row, "detail": {}}
                        passed = False
                        bisect_reasons = [row["reject_reasons"]]
                    else:
                        score_payload = score_probe_fn(probe, run_dir)
                        row = dict(score_payload.get("row") or {})
                        passed, bisect_reasons = evaluate_bisect_pass(
                            row, expected_orientation=expected_orient
                        )

                    if passed:
                        last_passing_probe = probe
                        last_passing_score = score_payload

                    next_l = st.record_result(
                        llen,
                        passed,
                        meta={
                            "job_id": job_id,
                            "cand_id": probe["cand"]["cand_id"],
                            "reasons": bisect_reasons,
                        },
                    )
                    LOGGER.info(
                        "[%s] L=%d aa -> %s (reasons=%s); next=%s, outcome=%s",
                        bkey,
                        llen,
                        "PASS" if passed else "FAIL",
                        bisect_reasons,
                        next_l,
                        st.outcome,
                    )

                    pse_str = ""
                    if st.done and st.best_pass is not None:
                        win_len = int(st.best_pass)
                        if (
                            last_passing_probe is not None
                            and int(last_passing_probe["cand"]["linker_len_aa"]) == win_len
                            and last_passing_score is not None
                        ):
                            win_probe, win_score = last_passing_probe, last_passing_score
                        else:
                            win_probe = _build_probe(bkey, hid, sid, topo, win_len)
                            win_score_p = run_dir / "scores" / f"{win_probe['job_id']}_score.json"
                            if win_score_p.exists():
                                win_score = json.loads(win_score_p.read_text(encoding="utf-8"))
                                scored_w = str(win_score.get("detail", {}).get("scored_cif") or "")
                                if scored_w:
                                    win_score["work_scored_cif"] = scored_w
                            else:
                                win_score = score_probe_fn(win_probe, run_dir)
                        pse_path = render_deliver_fn(
                            binder_key=bkey,
                            linker_len_aa=win_len,
                            cand=win_probe["cand"],
                            score_payload=win_score,
                            run_dir=run_dir,
                            n624_resi=n624_resi,
                            pse_dir=pse_dir,
                            deliver_mac=deliver_mac,
                        )
                        pse_str = str(pse_path)
                        st.pse_path = pse_str
                        LOGGER.info(
                            "[%s] Sweet-spot L*=%d aa %s: %s",
                            bkey,
                            win_len,
                            "rendered & delivered to Mac" if deliver_mac else "rendered locally",
                            pse_str,
                        )

                    with state_lock:
                        active_jobs.pop(bkey, None)
                        tsv_rows.append(
                            {
                                "binder_key": bkey,
                                "head_id": hid,
                                "stalk_id": sid,
                                "topology": topo,
                                "linker_len_aa": llen,
                                "cand_id": probe["cand"]["cand_id"],
                                "job_id": job_id,
                                "bisect_step": len(st.history),
                                "bisect_pass": passed,
                                "sweet_spot_L": st.best_pass if st.done else "",
                                "outcome": st.outcome if st.done else "BISECTING",
                                "intact": row.get("intact", ""),
                                "pos_pass": row.get("pos_pass", ""),
                                "n_gals_engaged": row.get("n_gals_engaged", ""),
                                "ch_pi_trp_tyr_gal": row.get("ch_pi_trp_tyr_gal", ""),
                                "o4_hbond_ok": row.get("o4_hbond_ok", ""),
                                "full_bare_clash_3A": row.get("full_bare_clash_3A", ""),
                                "severe_clashes_18A": row.get("severe_clashes_18A", ""),
                                "tip_splay_A": row.get("tip_splay_A", ""),
                                "c3_perm_rmsd_A": row.get("c3_perm_rmsd_A", ""),
                                "stalk_ipsae_min": row.get("stalk_ipsae_min", ""),
                                "stalk_ipsae_pae_only_min": row.get("stalk_ipsae_pae_only_min", ""),
                                "stalk_mean_pae_max_A": row.get("stalk_mean_pae_max_A", ""),
                                "stalk_plddt_min": row.get("stalk_plddt_min", ""),
                                "stalk_helix_frac_min": row.get("stalk_helix_frac_min", ""),
                                "stalk_orientation_obs": row.get("stalk_orientation_obs", ""),
                                "ranking_score": row.get("ranking_score", ""),
                                "gal_iptm_mean": row.get("gal_iptm_mean", ""),
                                "reject_reasons": "; ".join(bisect_reasons),
                                "pse_path": pse_str,
                                "updated_utc": _utc_now(),
                            }
                        )
                        _persist_locked()
            finally:
                work_q.task_done()

    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_parallel) as ex:
        futs = [ex.submit(_worker) for _ in range(eff_parallel)]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    return {
        "status": "LINKER_BISECT_COMPLETE",
        "run_dir": str(run_dir),
        "status_json": str(status_path),
        "summary_tsv": str(summary_tsv_path),
        "max_parallel": eff_parallel,
        "binders": {k: states[k].to_dict() for k, _, _, _ in binder_specs},
    }


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime

    ap = argparse.ArgumentParser(description="Autonomous Binary-Search Linker Controller.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE_DIR)
    ap.add_argument("--pool-status-json", type=Path, default=DEFAULT_POOL_STATUS_JSON)
    ap.add_argument("--pse-dir", type=Path, default=DEFAULT_PSE_DIR)
    ap.add_argument("--deliver-mac", action="store_true", help="Also rsync rendered .pse files to Mac via ops.py deliver.")
    ap.add_argument("--max-parallel", type=int, default=None)
    ap.add_argument("--min-len", type=int, default=MIN_LINKER_LEN)
    ap.add_argument("--max-len", type=int, default=MAX_LINKER_LEN)
    ap.add_argument("--start-len", type=int, default=START_LINKER_LEN)
    ap.add_argument("--poll-sec", type=float, default=10.0)
    ap.add_argument("--timeout-sec", type=float, default=5400.0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)

    res = run_linker_bisect(
        run_dir=args.run_dir,
        queue_dir=args.queue_dir,
        pool_status_json=args.pool_status_json,
        pse_dir=args.pse_dir,
        deliver_mac=args.deliver_mac,
        max_parallel=args.max_parallel,
        min_len=args.min_len,
        max_len=args.max_len,
        start_len=args.start_len,
        poll_s=args.poll_sec,
        timeout_s=args.timeout_sec,
        resume=not args.no_resume,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "binders"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
