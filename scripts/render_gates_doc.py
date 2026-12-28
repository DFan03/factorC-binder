#!/usr/bin/env python3
"""Render or verify the locked v1.0 gates table in AGENTS.md from config/gates_factorc_v1_0_locked.yaml."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from factorc_gates import DEFAULT_GATES_YAML, get_gates_metadata, load_gates

START_MARKER = "<!-- GATES_FACTORC_TABLE_START -->"
END_MARKER = "<!-- GATES_FACTORC_TABLE_END -->"
DEFAULT_AGENTS_MD = REPO_ROOT / "AGENTS.md"


def render_table(yaml_path: Path = DEFAULT_GATES_YAML) -> str:
    cfg = load_gates(yaml_path, use_cache=False)
    meta = get_gates_metadata(yaml_path)
    sh = cfg["sequence_hygiene"]
    pt = cfg["process_and_tooling"]
    cs = cfg["cut_scar_and_domain_swap"]
    nl = cfg["natural_lectin_parity"]
    sf = cfg["site_lock_foot"]
    md = cfg["md_stats"]

    lines = [
        START_MARKER,
        f"### Locked Gate Table (`v{meta['gates_version']}` · `{cfg['status']}` · sha256 `{meta['gates_sha256'][:12]}`)",
        "> Auto-generated from `config/gates_factorc_v1_0_locked.yaml` by `scripts/render_gates_doc.py` — do NOT hand-edit.",
        "",
        "| Stage | Metric | Locked Threshold (`v1.0`) |",
        "|---|---|---|",
        f"| Hygiene | `cys` / `pro` / `forbid_nxst` / `aa_only` / `no_pocket_weak` | `<= {sh['forbid_cys_count_max']}` / `<= {sh['forbid_pro_count_max']}` / `{sh['forbid_nxst_sequon']}` / `{sh['aa_only_orders']}` / `{sh['no_intentional_pocket_weakening']}` |",
        f"| Process | `forbid_rfd3` / `prefilter_fastrelax` / `intact_val` / `max_seqs_per_bb` | `{pt['forbid_rfd3']}` / `{pt['mandatory_prefilter_fastrelax']}` / `{pt['intact_full_length_validation_required']}` / `{pt['max_seqs_per_parent_backbone']}` |",
        f"| Cut Scar & 2× | `scars` / `dHydSASA` / `apo2x_ipSAE` / `apo2x_ipTM` / `rg_norm` | `<= {cs['unmitigated_cut_scars_max']}` / `<= {cs['cut_scar_delta_hyd_sasa_max']}` / `< {cs['apo2x_homodimer_ipsae_max']}` / `< {cs['apo2x_homodimer_iptm_max']}` / `<= {cs['rod_collapse_rg_norm_max']}` |",
        f"| Lectin Parity | `CH-pi` / `Gal-O4 HB` / `buried_OH` / `core_Fuc` / `broken_bond` | `>= {nl['min_ch_pi_trp_tyr_count']} <= {nl['ch_pi_max_dist_A']} A` / `>= {nl['min_gal_o4_hbonds']} <= {nl['gal_o4_hbond_max_dist_A']} A` / `{nl['max_buried_oh']}` / `{nl['max_core_fuc_contacts']}` / `{nl['max_broken_glycan_bonds']} (<= {nl['glycan_bond_max_dist_A']} A)` |",
        f"| Site-Lock Foot | `Kd_prot` / `polar_BSA` / `HB+SB` / `hyd_hotspots` | `{sf['kd_prot_uM_min']:.0f}-{sf['kd_prot_uM_max']:.0f} uM` / `{sf['polar_bsa_min_A2']:.0f}-{sf['polar_bsa_max_A2']:.0f} A^2` / `{sf['min_hb_sb']}-{sf['max_hb_sb']}` / `{sf['max_hyd_hotspots']}` |",
        f"| MD Stats | `min_reps` / `eq_window` / `margin_sigma` / `on,off f_3Gal` | `>= {md['min_replicates']}` / `{md['equilibrated_window_required']}` / `>= {md['min_margin_sigma']} s` / `>= {md['control_min_f_3gal']}, <= {md['offtarget_max_f_3gal']}` |",
        END_MARKER,
    ]
    return "\n".join(lines) + "\n"


def _replace_block(text: str, block: str) -> str:
    if START_MARKER in text and END_MARKER in text:
        i0 = text.index(START_MARKER)
        i1 = text.index(END_MARKER) + len(END_MARKER)
        if i1 < len(text) and text[i1 : i1 + 1] == "\n":
            i1 += 1
        return text[:i0] + block + text[i1:]
    sep = "\n" if text.endswith("\n") else "\n\n"
    return text + sep + block


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", type=Path, default=DEFAULT_GATES_YAML)
    ap.add_argument("--agents-md", type=Path, default=DEFAULT_AGENTS_MD)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print", dest="do_print", action="store_true")
    mode.add_argument("--write", dest="do_write", action="store_true")
    mode.add_argument("--check", dest="do_check", action="store_true")
    args = ap.parse_args()

    block = render_table(args.yaml)
    if args.do_print:
        sys.stdout.write(block)
        return 0

    agents_md = Path(args.agents_md)
    if not agents_md.is_file():
        print(f"ERROR: missing {agents_md}", file=sys.stderr)
        return 2
    current = agents_md.read_text(encoding="utf-8")

    if args.do_write:
        updated = _replace_block(current, block)
        agents_md.write_text(updated, encoding="utf-8")
        print(f"WROTE {agents_md} ({len(block)} bytes table block)")
        return 0

    if START_MARKER not in current or END_MARKER not in current:
        print(f"STALE: markers missing in {agents_md}", file=sys.stderr)
        return 1
    i0 = current.index(START_MARKER)
    i1 = current.index(END_MARKER) + len(END_MARKER)
    existing = current[i0:i1].strip()
    if existing != block.strip():
        print(f"STALE: table in {agents_md} does not match {args.yaml}", file=sys.stderr)
        return 1
    print(f"OK: {agents_md} matches {args.yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
