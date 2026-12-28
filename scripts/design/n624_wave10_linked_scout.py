#!/usr/bin/env python3
"""Wave 10 Fast-Preview Linked Heterobivalent Scout + Closed-Loop `±2 aa` Linker Controller + M2 Screen.

Reuses `n624_wave10_colab_scorer`, `n624_wave9_dual_competition`, `af3_hall`, `n624_glyco_bench`,
and `n624_wave10_dryrun` helpers with per-job AF3 resumability and `.done_*` completion stamps.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

DESIGN_DIR = Path(__file__).resolve().parent
HALL_DIR = DESIGN_DIR.parent / "hallucination"
COLAB_DIR = DESIGN_DIR.parent / "colab"
for _p in (str(DESIGN_DIR), str(HALL_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import n624_glyco_bench as gb  # noqa: E402
import n624_glyco_wave8 as w8  # noqa: E402
import n624_wave9_dual_competition as w9  # noqa: E402
import n624_wave10_colab_scorer as cs  # noqa: E402
import n624_wave10_dryrun as w10  # noqa: E402
from af3_hall import predictor as hall_pred  # noqa: E402
from af3_hall import scoring as hall_score  # noqa: E402

LOG = logging.getLogger("n624_wave10_linked_scout")

DEFAULT_SCOUT_RUN_DIR = "<DATA_ROOT>/pd/runs/2026-11-27_n624_wave10_linked_scout"

NTF2_04_SEQ = (
    "TYTEEQIQQALTRVFNDADFVAEATAIGAAVSGHTYTDASWTDVEVKRIGKGKFEVTYTSSGVEDGVAYTEK"
    "QTFLVEVNENGEVTAYKQLGTSYTADQKATREAQNKALLNKYLQKALAAF"
)
M2_S02_033_SEQ = "SELEELYRKGIELAEKLNDEEAKEKIEELYYKQDKEGLKELIKELEEKL"
M2_S01_044_SEQ = "ITISQLKYVYENYRDKLSQKELEEVEEALEKKDVSLLSKETKEKVKKILEES"

M2_MONO_SPECS: tuple[dict[str, str], ...] = (
    {
        "design_id": "m2_s02_033_mono",
        "parent_backbone_id": "s02_m2_s345_033",
        "sequence": M2_S02_033_SEQ,
    },
    {
        "design_id": "m2_s01_044_mono",
        "parent_backbone_id": "s01_m2_s345_044",
        "sequence": M2_S01_044_SEQ,
    },
)

LINKED_SPECS: tuple[dict[str, Any], ...] = (
    {
        "design_id": "01_ntf2_04__L6__s02_033",
        "m1_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "m2_id": "s02_m2_s345_033",
        "m1_seq": NTF2_04_SEQ,
        "m2_seq": M2_S02_033_SEQ,
        "linker_id": "L6_GGGSGS",
        "linker_seq": "GGGSGS",
        "best_fusion_term": "N",
        "is_wt_lectin": False,
    },
    {
        "design_id": "02_ntf2_04__L8__s02_033",
        "m1_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "m2_id": "s02_m2_s345_033",
        "m1_seq": NTF2_04_SEQ,
        "m2_seq": M2_S02_033_SEQ,
        "linker_id": "L8_GGGSGGGS",
        "linker_seq": "GGGSGGGS",
        "best_fusion_term": "N",
        "is_wt_lectin": False,
    },
    {
        "design_id": "03_s01_044__L10__ntf2_04",
        "m1_id": "m1v2_opt1a_ctx_cath_3_10_450_06_lmpnn03_v2pol",
        "m2_id": "s01_m2_s345_044",
        "m1_seq": NTF2_04_SEQ,
        "m2_seq": M2_S01_044_SEQ,
        "linker_id": "L10_GGGGS2",
        "linker_seq": "GGGGSGGGGS",
        "best_fusion_term": "C",
        "is_wt_lectin": False,
    },
    {
        "design_id": "04_WT_Gal3C__L6__s02_033",
        "m1_id": "WT_LECTIN-Gal3C-C173S",
        "m2_id": "s02_m2_s345_033",
        "m1_seq": cs.GAL3C_C173S_SEQ,
        "m2_seq": M2_S02_033_SEQ,
        "linker_id": "L6_GGGSGS",
        "linker_seq": "GGGSGS",
        "best_fusion_term": "N",
        "is_wt_lectin": True,
    },
)


def assemble_linked_spec(
    spec: Mapping[str, Any],
    *,
    design_id: str | None = None,
    linker_id: str | None = None,
    linker_seq: str | None = None,
    module_role: str = "FUSION_SCOUT",
) -> dict[str, Any]:
    """Assemble and hygiene-verify a single linked construct from a spec and optional linker override."""
    did = str(design_id or spec["design_id"])
    lid = str(linker_id or spec["linker_id"])
    lseq = str(linker_seq or spec["linker_seq"])
    is_wt = bool(spec["is_wt_lectin"])

    fus = cs.assemble_directed_fusion_sequence(
        m2_seq=str(spec["m2_seq"]),
        m1_seq=str(spec["m1_seq"]),
        linker_seq=lseq,
        best_fusion_term=str(spec["best_fusion_term"]),
        is_wt_lectin=is_wt,
        append_his6=False,
    )
    if not is_wt:
        if int(fus["hygiene_000_ok"]) != 1:
            raise ValueError(f"{did} failed 0/0/0 hygiene: {fus}")
    else:
        if int(fus["cys_cnt"]) != 0:
            raise ValueError(f"{did} has non-zero Cys count: {fus['cys_cnt']}")

    return {
        **w10.make_lineage_fields(
            module_role=module_role,
            parent_backbone_id=f"{spec['m2_id']}+{spec['m1_id']}",
            sequence_track="wt_lectin_fusion" if is_wt else "heterobivalent_fusion",
            parent_wt_id=str(spec["m2_id"]),
            linker_id=lid,
            oracle_seed="1",
            seq=str(fus["sequence"]),
        ),
        **fus,
        "length": len(str(fus["sequence"])),
        "linker_len": len(lseq),
        "design_id": did,
        "m1_id": str(spec["m1_id"]),
        "m2_id": str(spec["m2_id"]),
        "linker_id": lid,
        "linker_seq": lseq,
        "is_wt_lectin": int(is_wt),
    }


def build_linked_constructs() -> list[dict[str, Any]]:
    """Assemble and hygiene-verify the 4 baseline linked scout constructs."""
    return [assemble_linked_spec(spec) for spec in LINKED_SPECS]


def validate_closed_loop_linkers() -> None:
    """Verify every linker in `cs.CLOSED_LOOP_LINKERS` has exact length and `0 C / 0 P / 0 sequon` hygiene."""
    for llen, (lid, lseq) in sorted(cs.CLOSED_LOOP_LINKERS.items()):
        hyg = w10.count_seq_hygiene(lseq)
        if len(lseq) != int(llen):
            raise ValueError(f"CLOSED_LOOP_LINKERS[{llen}] ({lid}) has len={len(lseq)}, expected {llen}")
        if int(hyg["hygiene_000_ok"]) != 1:
            raise ValueError(f"CLOSED_LOOP_LINKERS[{llen}] ({lid}={lseq}) violates 0/0/0 hygiene: {hyg}")


def print_dry_check(constructs: list[dict[str, Any]], screen_m2_tsv: str = "") -> None:
    """Print assembled linked constructs, M2 monomers, and `CLOSED_LOOP_LINKERS` hygiene check."""
    validate_closed_loop_linkers()
    print("=== Wave 10 Linked Scout Dry Check (4 Linked Constructs) ===")
    for c in constructs:
        print(
            f"{c['design_id']} | topology={c['topology']} | len={c['length']} | "
            f"m1_range=({c['m1_start']},{c['m1_end']}) | m2_range=({c['m2_start']},{c['m2_end']}) | "
            f"linker_range=({c['linker_start']},{c['linker_end']}) | "
            f"cys={c['cys_cnt']} pro={c['pro_cnt']} seq={c['sequon_cnt']} hyg000={c['hygiene_000_ok']}"
        )
        print(f"  seq={c['sequence']}")
    print("=== M2 Monomer Sanity Constructs (2) ===")
    for m in M2_MONO_SPECS:
        hyg = w10.count_seq_hygiene(m["sequence"])
        if int(hyg["hygiene_000_ok"]) != 1:
            raise ValueError(f"{m['design_id']} failed 0/0/0 hygiene: {hyg}")
        print(
            f"{m['design_id']} | len={len(m['sequence'])} | "
            f"cys={hyg['cys_cnt']} pro={hyg['pro_cnt']} seq={hyg['sequon_cnt']} hyg000={hyg['hygiene_000_ok']}"
        )
        print(f"  seq={m['sequence']}")
    print("=== CLOSED_LOOP_LINKERS (L4..L16, 0/0/0 verified) ===")
    for llen, (lid, lseq) in sorted(cs.CLOSED_LOOP_LINKERS.items()):
        hyg = w10.count_seq_hygiene(lseq)
        print(f"  L{llen:02d} | {lid} | {lseq} | cys={hyg['cys_cnt']} pro={hyg['pro_cnt']} seq={hyg['sequon_cnt']} hyg000={hyg['hygiene_000_ok']}")
    if screen_m2_tsv and Path(screen_m2_tsv).exists():
        rows = gb.read_tsv(Path(screen_m2_tsv))
        print(f"=== M2 Screen TSV ({screen_m2_tsv}): {len(rows)} rows ===")


def _evaluate_linked_construct(
    c: Mapping[str, Any],
    *,
    job_prefix: str,
    af3_root: Path,
    arm2_seq: str,
    n523_pos: int,
    msa_fields: tuple[str, str, list[Any]] | None,
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None,
    full_bare_atoms: list[dict[str, Any]],
    run_or_load: Callable[[Path, str, dict[str, Any]], tuple[Path, dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Run or load cached `apo`, `dual`, and `bare_arm2` AF3 predictions for one linked construct."""
    fseq = str(c["sequence"])
    m2_rng = (int(c["m2_start"]), int(c["m2_end"]))
    m1_rng = (int(c["m1_start"]), int(c["m1_end"]))
    lnk_start = int(c["linker_start"])
    lnk_end = int(c["linker_end"])

    # (a) Apo non-collapse
    jn_apo = f"{job_prefix}_apo".lower()
    apo_pl = {
        "name": jn_apo,
        "modelSeeds": [1],
        "dialect": "alphafold3",
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "B",
                    "sequence": fseq,
                    "unpairedMsa": f">B\n{fseq}\n",
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
    }
    cp_apo, _, cf_apo = run_or_load(af3_root / "apo", jn_apo, apo_pl)
    apo_m = cs.compute_apo_intra_domain_contacts(cp_apo, m2_range=m2_rng, m1_range=m1_rng)
    apo_plddt = round(100.0 * float(hall_score.compute_plddt(cf_apo, chain_id="B")), 2)

    # (b) Dual arm2 (N523+A3G3F, N624+A3G3F)
    jn_d = f"{job_prefix}_dual_s1".lower()
    pl_d = w9.build_arm2_dual_n523_n624_json(
        name=jn_d,
        arm2_seq=arm2_seq,
        n523_pos=n523_pos,
        binder_seq=fseq,
        n624_pos=w10.ARM2_N624_POS,
        msa_cache=msa_cache,
        seed=1,
    )
    cp_d, sm_d, _ = run_or_load(af3_root / "dual", jn_d, pl_d)
    dual_iptm = round(float(gb.extract_af3_chain_iptms(sm_d, bare=False)["glyco_ipTM"]), 4)
    dual_sc = cs.score_ternary_dual_structure(
        cp_d, m2_range=m2_rng, m1_range=m1_rng, full_bare_atoms=full_bare_atoms,
    )
    stretch_frac = round(
        cs.compute_linker_stretch_frac(cp_d, linker_start=lnk_start, linker_end=lnk_end, chain_id="B"),
        4,
    )

    # (c) Bare arm2 cross-check
    jn_b = f"{job_prefix}_bare_arm2_s1".lower()
    pl_b = hall_pred.build_af3_glyco_json(
        name=jn_b,
        target_seq=arm2_seq,
        target_n624_1based=w10.ARM2_N624_POS,
        glycoform=None,
        binder_seq=fseq,
        target_msa_fields=msa_fields,
        seed=1,
    )
    cp_b, sm_b, _ = run_or_load(af3_root / "bare_arm2", jn_b, pl_b)
    bare_iptm = round(float(gb.extract_af3_chain_iptms(sm_b, bare=True)["glyco_ipTM"]), 4)
    bare_sc = cs.score_ternary_dual_structure(
        cp_b, m2_range=m2_rng, m1_range=m1_rng, full_bare_atoms=full_bare_atoms,
    )

    return {
        **dict(c),
        "apo_intra_domain_contacts": apo_m["apo_intra_domain_contacts"],
        "apo_noncollapse_ok": apo_m["apo_noncollapse_ok"],
        "apo_pLDDT": apo_plddt,
        "dual_iptm": dual_iptm,
        "m2_sushi4_c45": dual_sc["m2_sushi4_c45"],
        "m1_n624_gly_c45": dual_sc["m1_n624_gly_c45"],
        "dual_m1_prot_c45": dual_sc["m1_prot_c45"],
        "fusion_n523_gly_c45": dual_sc["fusion_n523_gly_c45"],
        "fusion_ctld_c45": dual_sc["fusion_ctld_c45"],
        "full_bare_clash_3A": dual_sc["full_bare_clash_3A"],
        "full_bare_0clash_ok": dual_sc["full_bare_0clash_ok"],
        "dual_engagement_ok": dual_sc["dual_engagement_ok"],
        "stretch_frac": stretch_frac,
        "bare_arm2_iptm": bare_iptm,
        "bare_arm2_m2_sushi4_c45": bare_sc["m2_sushi4_c45"],
        "bare_arm2_m1_prot_c45": bare_sc["m1_prot_c45"],
        "glyco_over_bare_delta": round(dual_iptm - bare_iptm, 4),
        "dual_cif": str(cp_d),
        "apo_cif": str(cp_apo),
        "bare_cif": str(cp_b),
    }


def _run_closed_loop_controller(
    *,
    run: Path,
    af3_root: Path,
    arm2_seq: str,
    n523_pos: int,
    msa_fields: tuple[str, str, list[Any]] | None,
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None,
    full_bare_atoms: list[dict[str, Any]],
    run_or_load: Callable[[Path, str, dict[str, Any]], tuple[Path, dict[str, Any], dict[str, Any]]],
    max_loop_iters: int = 4,
) -> None:
    """Run closed-loop `±2 aa` AF3 linker length controller on the 4 baseline constructs."""
    validate_closed_loop_linkers()

    # Map exact baseline (m1_seq, m2_seq, linker_seq, term) -> baseline design_id so step 0 (and shared lengths) reuse baseline caches
    baseline_cache_key_to_prefix: dict[tuple[str, str, str, str], str] = {
        (
            str(s["m1_seq"]).strip().upper(),
            str(s["m2_seq"]).strip().upper(),
            str(s["linker_seq"]).strip().upper(),
            str(s["best_fusion_term"]).strip().upper(),
        ): str(s["design_id"])
        for s in LINKED_SPECS
    }

    trace_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []

    for spec in LINKED_SPECS:
        base_did = str(spec["design_id"])
        cur_len = len(str(spec["linker_seq"]))
        visited: set[int] = set()
        construct_steps: list[dict[str, Any]] = []

        for it in range(max(1, int(max_loop_iters))):
            if cur_len not in cs.CLOSED_LOOP_LINKERS:
                LOG.warning("Linker length %d not in CLOSED_LOOP_LINKERS for %s; stopping", cur_len, base_did)
                break
            visited.add(cur_len)
            lid, lseq = cs.CLOSED_LOOP_LINKERS[cur_len]

            cache_key = (
                str(spec["m1_seq"]).strip().upper(),
                str(spec["m2_seq"]).strip().upper(),
                lseq,
                str(spec["best_fusion_term"]).strip().upper(),
            )
            if cache_key in baseline_cache_key_to_prefix:
                job_prefix = baseline_cache_key_to_prefix[cache_key]
            else:
                job_prefix = f"{base_did}__cl_L{cur_len}"

            step_did = f"{base_did}__L{cur_len}"
            c = assemble_linked_spec(
                spec,
                design_id=step_did,
                linker_id=lid,
                linker_seq=lseq,
                module_role="FUSION_CLOSED_LOOP",
            )
            ev = _evaluate_linked_construct(
                c,
                job_prefix=job_prefix,
                af3_root=af3_root,
                arm2_seq=arm2_seq,
                n523_pos=n523_pos,
                msa_fields=msa_fields,
                msa_cache=msa_cache,
                full_bare_atoms=full_bare_atoms,
                run_or_load=run_or_load,
            )

            next_len, reason = cs.decide_next_linker_length(cur_len, ev, visited)
            step_row = {
                **ev,
                "base_design_id": base_did,
                "iter_idx": it,
                "job_prefix": job_prefix,
                "next_linker_len": "" if next_len is None else int(next_len),
                "decision_reason": reason if (next_len is None or it < int(max_loop_iters) - 1) else f"{reason}_max_iters",
            }
            trace_rows.append(step_row)
            construct_steps.append(step_row)
            LOG.info(
                "closed_loop %s iter=%d L=%d dual_ok=%d apo_c=%d n523=%d stretch=%.3f -> next=%s (%s)",
                base_did,
                it,
                cur_len,
                int(ev["dual_engagement_ok"]),
                int(ev["apo_intra_domain_contacts"]),
                int(ev["fusion_n523_gly_c45"]),
                float(ev["stretch_frac"]),
                next_len,
                reason,
            )
            if next_len is None:
                break
            cur_len = next_len

        if construct_steps:
            best = max(
                construct_steps,
                key=lambda r: (
                    int(r["dual_engagement_ok"]),
                    int(r["apo_noncollapse_ok"]),
                    int(r["m2_sushi4_c45"]) + int(r["m1_n624_gly_c45"]),
                    -int(r["apo_intra_domain_contacts"]),
                    -int(r["linker_len"]),
                ),
            )
            best_rows.append(
                {
                    **best,
                    "steps_evaluated": len(construct_steps),
                    "lengths_visited": ",".join(str(x["linker_len"]) for x in construct_steps),
                }
            )

    w10.write_lineage_tsv(run / "closed_loop_trace.tsv", trace_rows)
    w10.write_lineage_tsv(run / "linked_scout_closed_loop.tsv", best_rows)
    done_stamp = run / ".done_closed_loop"
    done_stamp.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ\n"), encoding="utf-8")
    LOG.info(
        "Closed-loop DONE: %d trace steps, %d best constructs -> %s",
        len(trace_rows),
        len(best_rows),
        run / "linked_scout_closed_loop.tsv",
    )


def _run_m2_af3_screen(
    *,
    screen_tsv: Path,
    run: Path,
    af3_root: Path,
    arm2_seq: str,
    msa_path: Path | None,
    msa_cache: Mapping[tuple[str, str], tuple[str, str, list[Any]]] | None,
    full_bare_atoms: list[dict[str, Any]],
    run_or_load: Callable[[Path, str, dict[str, Any]], tuple[Path, dict[str, Any], dict[str, Any]]],
) -> None:
    """Fold every M2 monomer in `screen_tsv` on `Sushi4` and `arm2_n624_a3g3f` and write `m2_14lead_af3_screen.tsv`."""
    in_rows = gb.read_tsv(screen_tsv)
    sushi4_seq = arm2_seq[w10.ARM2_S4_RANGE[0] - 1 : w10.ARM2_S4_RANGE[1]]
    msa_s4 = hall_pred.extract_msa_fields(msa_path, sushi4_seq) if msa_path else None

    out_rows: list[dict[str, Any]] = []
    for r in in_rows:
        did = str(r["design_id"]).strip()
        bb_id = str(r.get("parent_backbone_id") or did).strip()
        mseq = str(r["sequence"]).strip().upper()
        if not did or not mseq:
            continue
        hyg = w10.count_seq_hygiene(mseq)

        # (a) Sushi4 monomer complex (matches cmd_stage_s2_af3)
        jn_s4 = f"{did}_sushi4_s1".lower()
        pl_s4 = hall_pred.build_af3_glyco_json(
            name=jn_s4,
            target_seq=sushi4_seq,
            target_n624_1based=624 - 573,
            glycoform=None,
            binder_seq=mseq,
            target_msa_fields=msa_s4,
            seed=1,
        )
        cp_s4, sm_s4, cf_s4 = run_or_load(af3_root / "m2_screen", jn_s4, pl_s4)
        m_s4 = w10.compute_m2_af3_metrics(cif_path=cp_s4, summary=sm_s4, confidences=cf_s4, ref_design_path=None)

        # (b) arm2_n624_a3g3f monomer complex
        jn_a2 = f"{did}_arm2_a3g3f_s1".lower()
        pl_a2 = cs.build_arm2_n624_a3g3f_af3_json(
            name=jn_a2,
            arm2_seq=arm2_seq,
            binder_seq=mseq,
            msa_cache=msa_cache,
            seed=1,
        )
        cp_a2, sm_a2, cf_a2 = run_or_load(af3_root / "m2_screen", jn_a2, pl_a2)
        m_a2 = w10.compute_m2_af3_metrics(cif_path=cp_a2, summary=sm_a2, confidences=cf_a2, ref_design_path=None)
        ip_bk = gb.extract_af3_chain_iptms(sm_a2, bare=False)
        sc_a2 = cs.score_ternary_dual_structure(
            cp_a2, m2_range=(1, len(mseq)), m1_range=(0, -1), full_bare_atoms=full_bare_atoms,
        )

        out_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_AF3_SCREEN",
                    parent_backbone_id=bb_id,
                    sequence_track=str(r.get("sequence_track") or "soluble_mpnn"),
                    parent_wt_id=str(r.get("parent_wt_id") or bb_id),
                    oracle_seed="1",
                    seq=mseq,
                ),
                "design_id": did,
                "length": len(mseq),
                "best_fusion_term": str(r.get("best_fusion_term") or ""),
                "d_term_glycent": r.get("d_term_glycent", ""),
                "mpnn_conf": r.get("mpnn_conf", ""),
                **hyg,
                "sushi4_ipTM": m_s4["ipTM"],
                "sushi4_ipSAE": m_s4["ipSAE"],
                "sushi4_binder_pLDDT": m_s4["binder_pLDDT"],
                "arm2_ipTM": m_a2["ipTM"],
                "arm2_binder_vs_target_iptm": round(float(ip_bk["glyco_binder_vs_target_iptm"]), 4),
                "arm2_ipSAE": m_a2["ipSAE"],
                "arm2_binder_pLDDT": m_a2["binder_pLDDT"],
                "m2_sushi4_c45": sc_a2["m2_sushi4_c45"],
                "fusion_ctld_c45": sc_a2["fusion_ctld_c45"],
                "full_bare_clash_3A": sc_a2["full_bare_clash_3A"],
                "full_bare_0clash_ok": sc_a2["full_bare_0clash_ok"],
                "sushi4_cif": str(cp_s4),
                "arm2_cif": str(cp_a2),
            }
        )

    out_rows.sort(
        key=lambda x: (
            -float(x["arm2_ipTM"]),
            -float(x["sushi4_ipTM"]),
            -float(x["arm2_ipSAE"]),
            str(x["design_id"]),
        )
    )
    w10.write_lineage_tsv(run / "m2_14lead_af3_screen.tsv", out_rows)
    done_stamp = run / ".done_m2_screen"
    done_stamp.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ\n"), encoding="utf-8")
    LOG.info("M2 AF3 screen DONE: %d rows -> %s", len(out_rows), run / "m2_14lead_af3_screen.tsv")


def run_scout(args: argparse.Namespace) -> int:
    """Run baseline scout, closed-loop `±2 aa` linker controller, and/or M2 AF3 monomer screen."""
    constructs = build_linked_constructs()
    if args.dry_check:
        print_dry_check(constructs, screen_m2_tsv=str(args.screen_m2_tsv or ""))
        return 0

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    af3_root = run / "af3_out"
    af3_root.mkdir(parents=True, exist_ok=True)

    ref_arm2_atoms = w10.parse_struct_heavy_atoms(Path(args.arm2_a3g3f_cif))
    full_bare_atoms = w10.parse_struct_heavy_atoms(Path(args.full_bare_cif))
    arm2_seq = cs._extract_chain_seq_from_atoms(ref_arm2_atoms, "A")
    n523_pos = w9.find_n523_pos_in_arm2(arm2_seq, expected_pos=88)
    msa_path = Path(args.msa_json) if args.msa_json and Path(args.msa_json).exists() else None
    msa_fields = hall_pred.extract_msa_fields(msa_path, arm2_seq) if msa_path else None
    msa_cache = {("", arm2_seq): msa_fields} if msa_fields is not None else None

    runner = hall_pred.AF3HotRunner(
        jax_cache_dir=args.jax_cache_dir,
        num_recycles=3,
        num_diffusion_samples=1,
        flash_attention="triton",
        buckets=cs.PROD_AF3_BUCKETS,
    )

    def _run_or_load(sub_dir: Path, jname: str, payload: dict[str, Any]) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        od = sub_dir / jname
        if (od / f"{jname}_summary_confidences.json").exists():
            LOG.info("Resuming cached AF3 job: %s", jname)
            return hall_pred._read_af3_outputs(od, jname)
        return runner.predict_json(payload, od, jname)

    run_closed_loop = bool(args.closed_loop)
    screen_m2_tsv = str(args.screen_m2_tsv or "").strip()

    if run_closed_loop:
        _run_closed_loop_controller(
            run=run,
            af3_root=af3_root,
            arm2_seq=arm2_seq,
            n523_pos=n523_pos,
            msa_fields=msa_fields,
            msa_cache=msa_cache,
            full_bare_atoms=full_bare_atoms,
            run_or_load=_run_or_load,
            max_loop_iters=int(args.max_loop_iters),
        )

    if screen_m2_tsv:
        _run_m2_af3_screen(
            screen_tsv=Path(screen_m2_tsv),
            run=run,
            af3_root=af3_root,
            arm2_seq=arm2_seq,
            msa_path=msa_path,
            msa_cache=msa_cache,
            full_bare_atoms=full_bare_atoms,
            run_or_load=_run_or_load,
        )

    if run_closed_loop or screen_m2_tsv:
        return 0

    # Default baseline scout mode: 2 M2 monomer arm2_a3g3f sanity folds + 4 linked constructs
    mono_rows: list[dict[str, Any]] = []
    for spec in M2_MONO_SPECS:
        did = str(spec["design_id"])
        mseq = str(spec["sequence"])
        hyg = w10.count_seq_hygiene(mseq)
        if int(hyg["hygiene_000_ok"]) != 1:
            raise ValueError(f"{did} failed 0/0/0 hygiene: {hyg}")

        jn_m = f"{did}_arm2_a3g3f_s1".lower()
        pl_m = cs.build_arm2_n624_a3g3f_af3_json(
            name=jn_m, arm2_seq=arm2_seq, binder_seq=mseq, msa_cache=msa_cache, seed=1,
        )
        cp_m, sm_m, cf_m = _run_or_load(af3_root / "m2_mono", jn_m, pl_m)
        m_met = w10.compute_m2_af3_metrics(cif_path=cp_m, summary=sm_m, confidences=cf_m, ref_design_path=None)
        ip_bk = gb.extract_af3_chain_iptms(sm_m, bare=False)
        sc_m = cs.score_ternary_dual_structure(
            cp_m, m2_range=(1, len(mseq)), m1_range=(0, -1), full_bare_atoms=full_bare_atoms,
        )
        mono_rows.append(
            {
                **w10.make_lineage_fields(
                    module_role="M2_MONO_SANITY",
                    parent_backbone_id=str(spec["parent_backbone_id"]),
                    sequence_track="soluble_mpnn",
                    parent_wt_id=str(spec["parent_backbone_id"]),
                    oracle_seed="1",
                    seq=mseq,
                ),
                "design_id": did,
                "length": len(mseq),
                **hyg,
                "ipTM": m_met["ipTM"],
                "binder_vs_target_iptm": round(float(ip_bk["glyco_binder_vs_target_iptm"]), 4),
                "ipSAE": m_met["ipSAE"],
                "binder_pLDDT": m_met["binder_pLDDT"],
                "m2_sushi4_c45": sc_m["m2_sushi4_c45"],
                "fusion_ctld_c45": sc_m["fusion_ctld_c45"],
                "full_bare_clash_3A": sc_m["full_bare_clash_3A"],
                "full_bare_0clash_ok": sc_m["full_bare_0clash_ok"],
                "cif": str(cp_m),
            }
        )
    w10.write_lineage_tsv(run / "m2_mono_sanity.tsv", mono_rows)
    LOG.info("Wrote %d M2 monomer sanity rows -> %s", len(mono_rows), run / "m2_mono_sanity.tsv")

    scout_rows: list[dict[str, Any]] = []
    for c in constructs:
        ev = _evaluate_linked_construct(
            c,
            job_prefix=str(c["design_id"]),
            af3_root=af3_root,
            arm2_seq=arm2_seq,
            n523_pos=n523_pos,
            msa_fields=msa_fields,
            msa_cache=msa_cache,
            full_bare_atoms=full_bare_atoms,
            run_or_load=_run_or_load,
        )
        scout_rows.append(ev)

    w10.write_lineage_tsv(run / "linked_scout_summary.tsv", scout_rows)
    done_stamp = run / ".done_linked_scout"
    done_stamp.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ\n"), encoding="utf-8")
    LOG.info("Linked scout DONE -> %s (stamp: %s)", run / "linked_scout_summary.tsv", done_stamp)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run", default=DEFAULT_SCOUT_RUN_DIR)
    ap.add_argument("--arm2-a3g3f-cif", default=w10.DEFAULT_ARM2_A3G3F_CIF)
    ap.add_argument("--full-bare-cif", default=w10.DEFAULT_FULL_BARE_CIF)
    ap.add_argument("--msa-json", default=w10.DEFAULT_MSA_JSON)
    ap.add_argument("--jax-cache-dir", default=w8.DEFAULT_JAX_CACHE)
    ap.add_argument("--dry-check", action="store_true", help="Print assembled sequences/ranges/hygiene and exit 0")
    ap.add_argument("--closed-loop", action="store_true", help="Run closed-loop +-2 aa AF3 linker controller")
    ap.add_argument("--max-loop-iters", type=int, default=4, help="Max iterations per construct in --closed-loop mode")
    ap.add_argument("--screen-m2-tsv", default="", help="Optional TSV of M2 monomers to screen on Sushi4 + arm2_a3g3f")
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)sZ [%(name)s] %(message)s")
    logging.Formatter.converter = time.gmtime
    ap = build_parser()
    args = ap.parse_args(argv)
    w10.seed_all(int(args.seed))
    return run_scout(args)


if __name__ == "__main__":
    raise SystemExit(main())
