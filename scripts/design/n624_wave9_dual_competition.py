#!/usr/bin/env python3
"""Wave 9 Bonus Intact arm2 Competition Assay: `arm2_n523_only` vs `arm2_dual_n523_n624` (3 seeds).

Evaluates the Top 5 Wave 9 champions directly on intact 215-aa `arm2` (`436..650`) with:
  - Test A (`arm2_n523_only`, 512 bucket): `A3G3F` (`C..N`) on `N523` only (`N624` bare).
  - Test B (`arm2_dual_n523_n624`, 768 bucket): BOTH `N523` (`C..N`) AND `N624` (`O..Z`)
    glycosylated simultaneously with 12-sugar `A3G3F` (`24` sugar chains `C..Z`).

Reuses `af3_hall.predictor.build_state_af3_json`, `n624_glyco_bench`, `n624_glyco_wave3`,
and `n624_glyco_wave8`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
REPO_ROOT = DESIGN_DIR.parent.parent
for _p in (str(DESIGN_DIR), str(HALL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave3 as w3  # noqa: E402
import n624_glyco_wave8 as w8  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402

LOG = logging.getLogger("n624_wave9_dual_competition")

TOP5_WAVE9_DESIGNS: tuple[str, ...] = (
    "H1_7A_S92Q",
    "H1_7A_S86Q",
    "H1_7A_E48D",
    "H1_7A_T75E",
    "H1_7A_E48D_T75E_S92Q",
)
DEFAULT_WAVE9_MASTER = str(
    REPO_ROOT / "glyco_binders" / "results" / "wave9_rational_n523_counter" / "wave9_master.tsv"
)
COMPETITION_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024)
N523_CHAINS: frozenset[str] = frozenset(chr(c) for c in range(ord("C"), ord("N") + 1))
N624_CHAINS: frozenset[str] = frozenset(chr(c) for c in range(ord("O"), ord("Z") + 1))


def load_top5_wave9_designs(
    wave9_master_tsv: Path = Path(DEFAULT_WAVE9_MASTER),
    design_ids: Sequence[str] = TOP5_WAVE9_DESIGNS,
) -> list[dict[str, Any]]:
    """Load the Top 5 Wave 9 champions from `wave9_master.tsv` and assert `0 C / 0 P / 0 sequon`."""
    p = Path(wave9_master_tsv)
    if not p.exists():
        raise FileNotFoundError(f"Missing Wave 9 master TSV: {p}")
    rows = gb.read_tsv(p)
    by_id = {str(r.get("design_id") or "").strip(): r for r in rows}

    selected: list[dict[str, Any]] = []
    for did in design_ids:
        row = by_id.get(did)
        if row is None:
            raise ValueError(f"Required Wave 9 champion {did!r} missing from {p}")
        seq = str(row.get("sequence") or "").strip().upper()
        if not seq:
            raise ValueError(f"Empty sequence for {did!r} in {p}")
        cys = seq.count("C")
        pro = seq.count("P")
        seq_cnt = len(gb.SEQUON_LOOKAHEAD_RE.findall(seq))
        if cys != 0 or pro != 0 or seq_cnt != 0:
            raise ValueError(f"Champion {did} violates 0 C / 0 P / 0 sequon: C={cys}, P={pro}, seq={seq_cnt}")
        selected.append(
            {
                "design_id": did,
                "sequence": seq,
                "binder_len": len(seq),
                "cys_cnt": 0,
                "pro_cnt": 0,
                "sequon_cnt": 0,
                "single_site_a3g3f_mean": row.get("arm2_a3g3f_ipTM_mean", ""),
                "single_site_n523_mean": row.get("decoy_n523_iptm_mean", ""),
                "single_site_delta_bare_mean": row.get("delta_vs_bare_3seed_mean", ""),
            }
        )
    return selected


def find_n523_pos_in_arm2(arm2_seq: str, expected_pos: int = 88) -> int:
    """Dynamically locate `N523` (1-based) in 215-aa `arm2_436_650` and assert `N-X-S/T` sequon + `N624` at 189."""
    seq = arm2_seq.strip().upper()
    if len(seq) != w8.ARM2_LEN:
        raise ValueError(f"Expected {w8.ARM2_LEN}-aa arm2 sequence, got {len(seq)} aa")

    if not (len(seq) >= 191 and seq[188] == "N" and seq[190] in ("S", "T")):
        raise ValueError(f"Expected N624 N-X-S/T sequon at 189..191 in arm2, got {seq[188:191]!r}")

    if (
        1 <= expected_pos <= len(seq) - 2
        and seq[expected_pos - 1] == "N"
        and seq[expected_pos + 1] in ("S", "T")
    ):
        return int(expected_pos)

    # Dynamic fallback search (excluding N624 at 189)
    hits = [
        i + 1
        for i in range(len(seq) - 2)
        if (i + 1) != 189 and seq[i] == "N" and seq[i + 2] in ("S", "T")
    ]
    if not hits:
        raise ValueError("Could not find N523 N-X-S/T sequon inside arm2 sequence")
    return int(min(hits, key=lambda p: abs(p - expected_pos)))


def build_arm2_n523_only_json(
    *,
    name: str,
    arm2_seq: str,
    n523_pos: int,
    binder_seq: str,
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 JSON for intact `arm2` glycosylated with `A3G3F` ONLY at `N523` (`C..N`; `N624` bare)."""
    state_spec = {
        "name": "arm2_n523_only",
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": arm2_seq},
            {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": int(n523_pos),
                "glycoform": "A3G3F",
            },
        ],
    }
    return hall_pred.build_state_af3_json(
        name=name,
        state_spec=state_spec,
        protomer_seqs={"B": binder_seq},
        msa_cache=msa_cache,
        seed=seed,
    )


def build_arm2_dual_n523_n624_json(
    *,
    name: str,
    arm2_seq: str,
    n523_pos: int,
    binder_seq: str,
    n624_pos: int = w8.ARM2_N624_POS,
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Build AF3 JSON for intact `arm2` doubly glycosylated with `A3G3F` at `N523` (`C..N`) AND `N624` (`O..Z`)."""
    state_spec = {
        "name": "arm2_dual_n523_n624",
        "chains": [
            {"type": "protein", "id": "A", "mutable": False, "sequence": arm2_seq},
            {"type": "protein", "id": "B", "mutable": True, "protomer": "B"},
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": int(n523_pos),
                "glycoform": "A3G3F",
            },
            {
                "type": "glycan",
                "anchor_chain": "A",
                "anchor_res_1based": int(n624_pos),
                "glycoform": "A3G3F",
            },
        ],
    }
    return hall_pred.build_state_af3_json(
        name=name,
        state_spec=state_spec,
        protomer_seqs={"B": binder_seq},
        msa_cache=msa_cache,
        seed=seed,
    )


def _check_shared_gpu(max_foreign_mib: int = 2000, allow_coexist_md: bool = True) -> None:
    """Polite shared-GPU guard matching `run_n624_glyco_wave9.sh`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        )
    except Exception:
        return
    my_uid = os.getuid()
    foreign_mib = 0
    foreign_md = 0
    for ln in out.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        pname = parts[1].lower()
        mem = int(float(parts[2]))
        try:
            st_uid = os.stat(f"/proc/{pid}").st_uid
        except OSError:
            continue
        if st_uid != my_uid:
            foreign_mib += mem
            if any(tok in pname for tok in ("gmx", "mdrun", "pmemd", "namd", "openmm", "lmp")):
                foreign_md += 1
    if foreign_mib > max_foreign_mib:
        raise RuntimeError(f"Shared GPU busy by foreign VRAM ({foreign_mib} MiB > {max_foreign_mib} MiB)")
    if not allow_coexist_md and foreign_md > 0:
        raise RuntimeError(f"Shared GPU busy by foreign active MD ({foreign_md} process)")


def _binder_contacts_to_chains(
    atoms: Sequence[Mapping[str, Any]],
    target_chains: frozenset[str],
    *,
    binder_chain: str = "B",
    cutoff: float = 4.5,
) -> int:
    """Count binder heavy atoms within `<= cutoff` A of any heavy atom in `target_chains`."""
    b_xyz = np.asarray(
        [a["xyz"] for a in atoms if a["group"] == "ATOM" and a["chain"] == binder_chain],
        dtype=np.float64,
    )
    g_xyz = np.asarray(
        [a["xyz"] for a in atoms if a["chain"] in target_chains],
        dtype=np.float64,
    )
    if len(b_xyz) == 0 or len(g_xyz) == 0:
        return 0
    dm = np.linalg.norm(b_xyz[:, None, :] - g_xyz[None, :, :], axis=-1)
    return int(np.sum(dm.min(axis=1) <= float(cutoff)))


def _binder_ctld_contacts(
    atoms: Sequence[Mapping[str, Any]],
    *,
    ctld_range: tuple[int, int] = w8.ARM2_CTLD_RANGE,
    binder_chain: str = "B",
    target_chain: str = "A",
    cutoff: float = 4.5,
) -> int:
    """Count heavy-atom pairs `<= cutoff` A between binder chain B and `arm2` CTLD (`1..129`)."""
    b_xyz = np.asarray(
        [a["xyz"] for a in atoms if a["group"] == "ATOM" and a["chain"] == binder_chain],
        dtype=np.float64,
    )
    c_xyz = np.asarray(
        [
            a["xyz"]
            for a in atoms
            if a["group"] == "ATOM"
            and a["chain"] == target_chain
            and int(ctld_range[0]) <= int(a["resnum"]) <= int(ctld_range[1])
        ],
        dtype=np.float64,
    )
    if len(b_xyz) == 0 or len(c_xyz) == 0:
        return 0
    dm = np.linalg.norm(b_xyz[:, None, :] - c_xyz[None, :, :], axis=-1)
    return int(np.sum(dm <= float(cutoff)))


def _classify_dual_site(n624_c45: int, n523_c45: int, ctld: int) -> str:
    if n624_c45 >= 15 and n523_c45 == 0 and ctld == 0:
        return "N624"
    if n523_c45 > n624_c45:
        return "N523"
    return "MIXED/NONE"


def score_dual_competition(
    designs: Sequence[Mapping[str, Any]],
    *,
    n523_only_out_dir: Path,
    dual_out_dir: Path,
    seeds: Sequence[int] = (1, 2, 3),
) -> list[dict[str, Any]]:
    """Score `arm2_n523_only` and `arm2_dual_n523_n624` across `seeds=[1, 2, 3]`."""
    results: list[dict[str, Any]] = []
    for base in designs:
        did = str(base["design_id"])
        did_lo = did.lower()
        row: dict[str, Any] = dict(base)

        # 1) Test A: arm2_n523_only
        n5_iptms: list[float] = []
        n5_ctlds: list[int] = []
        n5_c45s: list[int] = []
        for s_val in seeds:
            jname = f"{did_lo}_n523only_s{s_val}"
            res = gb.resolve_af3_run_files(n523_only_out_dir, jname, bare=False)
            if res is not None:
                sum_d = json.loads(res[0].read_text(encoding="utf-8"))
                ip = float(gb.extract_af3_chain_iptms(sum_d, bare=False)["glyco_ipTM"])
                atoms = w3.parse_mmcif_heavy_atoms(res[2])
                ctld = _binder_ctld_contacts(atoms)
                c45 = _binder_contacts_to_chains(atoms, N523_CHAINS)
                row[f"n523_only_iptm_s{s_val}"] = f"{ip:.4f}"
                n5_iptms.append(ip)
                n5_ctlds.append(ctld)
                n5_c45s.append(c45)
            else:
                row[f"n523_only_iptm_s{s_val}"] = ""

        row["n523_only_iptm_mean"] = f"{float(np.mean(n5_iptms)):.4f}" if n5_iptms else ""
        row["n523_only_iptm_std"] = f"{float(np.std(n5_iptms)):.4f}" if n5_iptms else ""
        row["n523_only_ctld_max"] = int(max(n5_ctlds)) if n5_ctlds else ""
        row["n523_only_n523_gly_c45_mean"] = f"{float(np.mean(n5_c45s)):.2f}" if n5_c45s else ""

        # 2) Test B: arm2_dual_n523_n624
        d_iptms: list[float] = []
        d_624s: list[int] = []
        d_523s: list[int] = []
        d_ctlds: list[int] = []
        site_choices: list[str] = []
        for s_val in seeds:
            jname = f"{did_lo}_dual_s{s_val}"
            res = gb.resolve_af3_run_files(dual_out_dir, jname, bare=False)
            if res is not None:
                sum_d = json.loads(res[0].read_text(encoding="utf-8"))
                ip = float(gb.extract_af3_chain_iptms(sum_d, bare=False)["glyco_ipTM"])
                atoms = w3.parse_mmcif_heavy_atoms(res[2])
                c624 = _binder_contacts_to_chains(atoms, N624_CHAINS)
                c523 = _binder_contacts_to_chains(atoms, N523_CHAINS)
                ctld = _binder_ctld_contacts(atoms)
                site = _classify_dual_site(c624, c523, ctld)
                row[f"dual_iptm_s{s_val}"] = f"{ip:.4f}"
                row[f"dual_n624_glycan_c45_s{s_val}"] = c624
                row[f"dual_n523_glycan_c45_s{s_val}"] = c523
                row[f"dual_arm2_ctld_c45_s{s_val}"] = ctld
                row[f"dual_site_chosen_s{s_val}"] = site
                d_iptms.append(ip)
                d_624s.append(c624)
                d_523s.append(c523)
                d_ctlds.append(ctld)
                site_choices.append(site)
            else:
                row[f"dual_iptm_s{s_val}"] = ""
                row[f"dual_n624_glycan_c45_s{s_val}"] = ""
                row[f"dual_n523_glycan_c45_s{s_val}"] = ""
                row[f"dual_arm2_ctld_c45_s{s_val}"] = ""
                row[f"dual_site_chosen_s{s_val}"] = ""

        row["dual_iptm_mean"] = f"{float(np.mean(d_iptms)):.4f}" if d_iptms else ""
        row["dual_iptm_std"] = f"{float(np.std(d_iptms)):.4f}" if d_iptms else ""
        row["dual_n624_glycan_c45_mean"] = f"{float(np.mean(d_624s)):.2f}" if d_624s else ""
        row["dual_n523_glycan_c45_mean"] = f"{float(np.mean(d_523s)):.2f}" if d_523s else ""
        row["dual_arm2_ctld_c45_mean"] = f"{float(np.mean(d_ctlds)):.2f}" if d_ctlds else ""
        row["dual_arm2_ctld_c45_max"] = int(max(d_ctlds)) if d_ctlds else ""

        n624_wins = sum(1 for sc in site_choices if sc == "N624")
        n523_wins = sum(1 for sc in site_choices if sc == "N523")
        n_tot = max(1, len(seeds))
        row["n624_wins_int"] = n624_wins
        row["n624_win_rate"] = f"{n624_wins}/{n_tot}"
        if n624_wins > n_tot / 2.0:
            dom = "N624"
        elif n523_wins > n_tot / 2.0:
            dom = "N523"
        else:
            dom = "MIXED/NONE"
        row["dual_dominant_site"] = dom
        results.append(row)

    return results


def run_dual_competition(
    *,
    run: Path,
    out_dir: Path,
    wave9_master_tsv: Path = Path(DEFAULT_WAVE9_MASTER),
    msa_json: Path | None = Path(w8.DEFAULT_MSA_JSON),
    arm2_fasta: str = "",
    seeds: Sequence[int] = (1, 2, 3),
    jax_cache_dir: str = w8.DEFAULT_JAX_CACHE,
    runner: Any | None = None,
    allow_coexist_md: bool = True,
) -> dict[str, Any]:
    """Run intact `arm2_n523_only` + `arm2_dual_n523_n624` competition assay across Top 5 Wave 9 champions."""
    out_dir.mkdir(parents=True, exist_ok=True)
    designs = load_top5_wave9_designs(wave9_master_tsv)
    _, arm2_seq = w8._ensure_arm2_fasta(run, out_dir, arm2_fasta)
    n523_pos = find_n523_pos_in_arm2(arm2_seq, expected_pos=88)

    msa_cache: dict[tuple[str, str], tuple[str, str, list[Any]]] | None = None
    if msa_json is not None and Path(msa_json).exists():
        msa_fields = hall_pred.extract_msa_fields(Path(msa_json), arm2_seq)
        msa_cache = {("", arm2_seq): msa_fields}

    n5_in = out_dir / "arm2_n523_only_in"
    n5_out = out_dir / "arm2_n523_only_out"
    dual_in = out_dir / "arm2_dual_n523_n624_in"
    dual_out = out_dir / "arm2_dual_n523_n624_out"
    n5_in.mkdir(parents=True, exist_ok=True)
    dual_in.mkdir(parents=True, exist_ok=True)

    for r in designs:
        did_lo = str(r["design_id"]).lower()
        b_seq = str(r["sequence"])
        for s_val in seeds:
            j_n5 = f"{did_lo}_n523only_s{s_val}"
            (n5_in / f"{j_n5}.json").write_text(
                json.dumps(
                    build_arm2_n523_only_json(
                        name=j_n5,
                        arm2_seq=arm2_seq,
                        n523_pos=n523_pos,
                        binder_seq=b_seq,
                        msa_cache=msa_cache,
                        seed=int(s_val),
                    )
                ),
                encoding="utf-8",
            )
            j_dual = f"{did_lo}_dual_s{s_val}"
            (dual_in / f"{j_dual}.json").write_text(
                json.dumps(
                    build_arm2_dual_n523_n624_json(
                        name=j_dual,
                        arm2_seq=arm2_seq,
                        n523_pos=n523_pos,
                        binder_seq=b_seq,
                        n624_pos=w8.ARM2_N624_POS,
                        msa_cache=msa_cache,
                        seed=int(s_val),
                    )
                ),
                encoding="utf-8",
            )

    shared_runner = runner
    pending_any = any(
        not (o_dir / jp.stem / f"{jp.stem}_summary_confidences.json").exists()
        for i_dir, o_dir in ((n5_in, n5_out), (dual_in, dual_out))
        for jp in sorted(i_dir.glob("*.json"))
    )
    if pending_any and shared_runner is None:
        _check_shared_gpu(max_foreign_mib=2000, allow_coexist_md=allow_coexist_md)
        shared_runner = hall_pred.AF3HotRunner(
            jax_cache_dir=jax_cache_dir,
            num_recycles=3,
            num_diffusion_samples=1,
            flash_attention="triton",
            buckets=COMPETITION_BUCKETS,
        )

    af3_counts = w8._run_af3_json_batches(
        (
            ("arm2_n523_only", n5_in, n5_out),
            ("arm2_dual_n523_n624", dual_in, dual_out),
        ),
        jax_cache_dir=jax_cache_dir,
        runner=shared_runner,
    )

    scored_rows = score_dual_competition(
        designs,
        n523_only_out_dir=n5_out,
        dual_out_dir=dual_out,
        seeds=seeds,
    )
    tsv_path = out_dir / "wave9_dual_n523_n624_competition.tsv"
    gb.write_tsv(tsv_path, scored_rows)

    summary = {
        "status": "COMPLETE",
        "n_designs": len(scored_rows),
        "seeds": [int(s) for s in seeds],
        "n523_pos_in_arm2": int(n523_pos),
        "n624_pos_in_arm2": int(w8.ARM2_N624_POS),
        "af3_calls_executed": af3_counts,
        "n_n624_dominant": sum(1 for r in scored_rows if r["dual_dominant_site"] == "N624"),
        "n_3of3_n624_wins": sum(1 for r in scored_rows if int(r["n624_wins_int"]) == len(seeds)),
        "tsv_path": str(tsv_path),
        "designs": scored_rows,
    }
    w8._write_json(out_dir / "wave9_dual_competition_summary.json", summary)
    LOG.info(
        "dual_competition DONE: %d designs, %d/%d N624-dominant -> %s",
        len(scored_rows),
        summary["n_n624_dominant"],
        len(scored_rows),
        tsv_path,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wave9-master", default=DEFAULT_WAVE9_MASTER)
    ap.add_argument("--msa-json", default=w8.DEFAULT_MSA_JSON)
    ap.add_argument("--arm2-fasta", default="")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)
    ap.add_argument("--allow-coexist-md", type=int, default=1)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ [%(name)s] %(message)s",
    )
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    run_dual_competition(
        run=Path(args.run),
        out_dir=Path(args.out_dir),
        wave9_master_tsv=Path(args.wave9_master),
        msa_json=Path(args.msa_json) if args.msa_json else None,
        arm2_fasta=str(args.arm2_fasta or ""),
        seeds=seeds,
        jax_cache_dir=args.jax_cache_dir,
        allow_coexist_md=bool(int(args.allow_coexist_md)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
