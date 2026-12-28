#!/usr/bin/env python3
"""Build and verify the AA-only SUMO-His Wet-Lab Ordering Package (2026-12-10).

Implements the locked Zero-Confounding Plan A tag & cleavage architecture:
  - Pair #01 <-> #02 (WT Gal-3C Monomer & Trimer):
      N-term His6-SUMO-GS ("MHHHHHHGS" + SMT3_98 + "GS" + bare_seq), Ulp1 cleavage
      Cleaved mature AA: "GS" + bare_seq
      External names: _CHis_ / _NHis_ -> _NSUMO_Mo / _NSUMO_Tri
  - All 20 Mini-Gal3 constructs (#03-#22: 8 matched pairs + 4 standalone monomers):
      C-term ENLYFQGS-SUMO-His6 ("M" + bare_seq + "ENLYFQGS" + SMT3_98 + "GSHHHHHH"), TEV cleavage
      Cleaved mature AA: "M" + bare_seq + "ENLYFQ"
      External names: _CHis_ -> _CTEVSUMO_

Reads strictly from:
  - results/wetlab_testable_panel_2026-12-02/wetlab_testable_panel_2026-12-02.tsv
  - glyco_binders/runs/sumo_trimer_af3_val_2026-12-10/scores/sumo_af3_full_scores_conditions.tsv

Outputs under results/wetlab_testable_panel_2026-12-10_sumo/wetlab_handover_package/:
  1. FactorC_N624_A3G3F_Binders_SUMO_His_Ordering_Sheet_2026-12-10.xlsx
  2. FactorC_N624_A3G3F_Binders_SUMO_His_Ordering_Sequences_2026-12-10.fasta
  3. FactorC_N624_A3G3F_Binders_SUMO_His_Cleaved_Sequences_2026-12-10.fasta
  4. wetlab_testable_panel_SUMO_His_2026-12-10.tsv
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_PANEL_TSV = (
    REPO_ROOT
    / "results/wetlab_testable_panel_2026-12-02/wetlab_testable_panel_2026-12-02.tsv"
)
SOURCE_AF3_SCORES_TSV = (
    REPO_ROOT
    / "glyco_binders/runs/sumo_trimer_af3_val_2026-12-10/scores/sumo_af3_full_scores_conditions.tsv"
)
OUT_DIR = (
    REPO_ROOT
    / "results/wetlab_testable_panel_2026-12-10_sumo/wetlab_handover_package"
)

XLSX_PATH = OUT_DIR / "FactorC_N624_A3G3F_Binders_SUMO_His_Ordering_Sheet_2026-12-10.xlsx"
FULL_FASTA_PATH = (
    OUT_DIR / "FactorC_N624_A3G3F_Binders_SUMO_His_Ordering_Sequences_2026-12-10.fasta"
)
CLEAVED_FASTA_PATH = (
    OUT_DIR / "FactorC_N624_A3G3F_Binders_SUMO_His_Cleaved_Sequences_2026-12-10.fasta"
)
OUT_TSV_PATH = OUT_DIR / "wetlab_testable_panel_SUMO_His_2026-12-10.tsv"

SMT3_98 = (
    "MSDSEVNQEAKPEVKPEVKPETHINLKVSDGSSEIFFKIKKTTPLRRLMEAFAKRQGKEMDSLRFLYDGIRIQADQTPEDLDMEDNDIIEAHREQIGG"
)
N_HIS_PREFIX = "MHHHHHHGS"
C_HIS_SUFFIX = "GSHHHHHH"
TEV_LINKER = "ENLYFQGS"
TEV_RETAINED = "ENLYFQ"
ULP1_LINKER = "GS"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
SEQUON_RE = re.compile(r"(?=(N[^P][ST]))")

# Average residue molecular weights (Da) + H2O (18.015 Da), matching Dec 2 panel.
AA_WEIGHTS: dict[str, float] = {
    "A": 71.0788,
    "R": 156.1875,
    "N": 114.1038,
    "D": 115.0886,
    "C": 103.1388,
    "E": 129.1155,
    "Q": 128.1307,
    "G": 57.0519,
    "H": 137.1411,
    "I": 113.1594,
    "L": 113.1594,
    "K": 128.1741,
    "M": 131.1926,
    "F": 147.1766,
    "P": 97.1167,
    "S": 87.0782,
    "T": 101.1051,
    "W": 186.2132,
    "Y": 163.1760,
    "V": 99.1326,
}

# Bjellqvist / ExPASy ProtParam pKa table (exact match to Dec 2 Excel pI).
BJ_POS = {"K": 10.0, "R": 12.0, "H": 5.98}
BJ_NEG = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
BJ_NTERM = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
BJ_CTERM = {"D": 4.55, "E": 4.75}

MATCHED_PAIR_MAP: dict[int, str] = {
    1: "Pair 1 (#01 <-> #02)",
    2: "Pair 1 (#01 <-> #02)",
    3: "Pair 2 (#03 <-> #12)",
    12: "Pair 2 (#03 <-> #12)",
    4: "Pair 3 (#04 <-> #13)",
    13: "Pair 3 (#04 <-> #13)",
    5: "Pair 4 (#05 <-> #14)",
    14: "Pair 4 (#05 <-> #14)",
    6: "Pair 5 (#06 <-> #15)",
    15: "Pair 5 (#06 <-> #15)",
    7: "Pair 6 (#07 <-> #16)",
    16: "Pair 6 (#07 <-> #16)",
    8: "Standalone 1 (#08)",
    9: "Standalone 2 (#09)",
    10: "Standalone 3 (#10)",
    11: "Standalone 4 (#11)",
    17: "Pair 7 (#17 <-> #18)",
    18: "Pair 7 (#17 <-> #18)",
    19: "Pair 8 (#19 <-> #20)",
    20: "Pair 8 (#19 <-> #20)",
    21: "Pair 9 (#21 <-> #22)",
    22: "Pair 9 (#21 <-> #22)",
}

SHEET1_COLUMNS = [
    "Order_No",
    "External_Name",
    "Legacy_Dec2_Name",
    "Internal_ID",
    "Arm_Category",
    "Matched_Pair_ID",
    "Oligomer_State",
    "Tag_Orientation",
    "Cleavage_Enzyme",
    "Cleavage_Site",
    "Full_Expression_AA_Sequence",
    "Full_Len_aa",
    "Full_MW_kDa",
    "Full_pI",
    "Cleaved_Mature_AA_Sequence",
    "Cleaved_Len_aa",
    "Cleaved_MW_kDa",
    "Cleaved_pI",
    "Uncleaved_Oligomer_MW_kDa",
    "Cleaved_Oligomer_MW_kDa",
    "Cys_Count",
    "DeNovo_Pro_Count",
    "AF3_SUMO_Apo3x_Stalk_OK",
    "AF3_SUMO_Apo3x_Stalk_iPAE",
    "Recommended_Cleavage_Buffer",
    "WetLab_Notes",
]


def calc_mw_da(seq: str) -> float:
    return sum(AA_WEIGHTS[aa] for aa in seq) + 18.015


def calc_pi_bjellqvist(seq: str) -> float:
    nt = BJ_NTERM.get(seq[0], 7.5)
    ct = BJ_CTERM.get(seq[-1], 3.55)
    lo, hi = 0.0, 14.0
    for _ in range(80):
        ph = 0.5 * (lo + hi)
        q = 1.0 / (1.0 + 10 ** (ph - nt)) - 1.0 / (1.0 + 10 ** (ct - ph))
        for aa in seq:
            if aa in BJ_POS:
                q += 1.0 / (1.0 + 10 ** (ph - BJ_POS[aa]))
            elif aa in BJ_NEG:
                q -= 1.0 / (1.0 + 10 ** (BJ_NEG[aa] - ph))
        if q > 0:
            lo = ph
        else:
            hi = ph
    return round(0.5 * (lo + hi), 2)


def strip_old_his(seq: str) -> str:
    s = seq.strip()
    if s.startswith(N_HIS_PREFIX):
        s = s[len(N_HIS_PREFIX) :]
    if s.endswith(C_HIS_SUFFIX):
        s = s[: -len(C_HIS_SUFFIX)]
    if "HHHHHH" in s:
        raise ValueError(f"Unexpected internal His6 motif after stripping: {s}")
    return s


def rename_external(order_no: int, legacy_name: str) -> str:
    if order_no == 1:
        assert legacy_name == "Gal3WT_CHis_Mo"
        return "Gal3WT_NSUMO_Mo"
    if order_no == 2:
        assert legacy_name == "Gal3WT_Rib_SMP2_HBNet5h_NHis_Tri"
        return "Gal3WT_Rib_SMP2_HBNet5h_NSUMO_Tri"
    if "_CHis_" not in legacy_name:
        raise ValueError(f"Expected _CHis_ in #{order_no} {legacy_name}")
    return legacy_name.replace("_CHis_", "_CTEVSUMO_")


def load_af3_sumo_scores() -> dict[tuple[int, str, int, str], dict[str, str]]:
    scores: dict[tuple[int, str, int, str], dict[str, str]] = {}
    with SOURCE_AF3_SCORES_TSV.open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (
                int(row["order_index"]),
                row["tag_mode"].strip(),
                int(row["linker_len"]),
                row["mode"].strip(),
            )
            scores[key] = row
    return scores


def build_rows() -> list[dict[str, Any]]:
    af3_scores = load_af3_sumo_scores()
    rows: list[dict[str, Any]] = []

    with SOURCE_PANEL_TSV.open(newline="") as f:
        src_rows = list(csv.DictReader(f, delimiter="\t"))

    assert len(src_rows) == 22, f"Expected 22 source rows, got {len(src_rows)}"

    for src in src_rows:
        order_no = int(src["order_index"])
        legacy_name = src["external_name"].strip()
        ext_name = rename_external(order_no, legacy_name)
        internal_id = src["internal_id"].strip()
        arm = src["arm"].strip()
        priority = src["priority"].strip()
        arm_label = src["arm_label"].strip()

        bare_from_col = src["sequence_bare"].strip()
        bare_from_his6 = strip_old_his(src["sequence_his6"].strip())
        if bare_from_col != bare_from_his6:
            raise ValueError(
                f"Bare sequence mismatch on #{order_no} {legacy_name}: "
                f"{bare_from_col} != {bare_from_his6}"
            )
        bare_seq = bare_from_col

        is_trimer = ext_name.endswith("_Tri")
        oligomer_state = "Trimer" if is_trimer else "Monomer"
        oligomer_mult = 3 if is_trimer else 1

        if order_no in (1, 2):
            tag_orientation = "N-term His6-SUMO-GS"
            cleavage_enzyme = "Ulp1"
            cleavage_site = "...EAHREQIGG | GS"
            full_seq = N_HIS_PREFIX + SMT3_98 + ULP1_LINKER + bare_seq
            cleaved_seq = ULP1_LINKER + bare_seq
            removed_kda = (calc_mw_da(full_seq) - calc_mw_da(cleaved_seq)) / 1000.0
            map_note = (
                f"Ulp1 removes N-term His6-SUMO ({removed_kda:.2f} kDa), leaving clean N-term GS-"
                + bare_seq[:4]
                + " (avoids P1'=Pro Ulp1 block on #01)."
            )
        else:
            tag_orientation = "C-term ENLYFQGS-SUMO-His6"
            cleavage_enzyme = "TEV"
            cleavage_site = "ENLYFQ | GS"
            full_seq = "M" + bare_seq + TEV_LINKER + SMT3_98 + C_HIS_SUFFIX
            cleaved_seq = "M" + bare_seq + TEV_RETAINED
            removed_kda = (calc_mw_da(full_seq) - calc_mw_da(cleaved_seq)) / 1000.0
            second_aa = bare_seq[0]
            if second_aa in ("S", "A"):
                map_note = (
                    f"E. coli MetAP cleaves leading M before {second_aa}; "
                    f"TEV removes C-term GS-SUMO-His6 ({removed_kda:.2f} kDa), leaving ...{TEV_RETAINED}."
                )
            elif second_aa == "D":
                map_note = (
                    "E. coli MetAP retains leading M before D; "
                    f"TEV removes C-term GS-SUMO-His6 ({removed_kda:.2f} kDa), leaving ...{TEV_RETAINED}."
                )
            else:
                raise ValueError(f"Unexpected N-term bare residue {second_aa} on #{order_no}")

        full_mw_da = calc_mw_da(full_seq)
        cleaved_mw_da = calc_mw_da(cleaved_seq)

        full_mw_kda = round(full_mw_da / 1000.0, 2)
        cleaved_mw_kda = round(cleaved_mw_da / 1000.0, 2)
        uncleaved_oligo_mw_kda = round((full_mw_da * oligomer_mult) / 1000.0, 2)
        cleaved_oligo_mw_kda = round((cleaved_mw_da * oligomer_mult) / 1000.0, 2)

        full_pi = calc_pi_bjellqvist(full_seq)
        cleaved_pi = calc_pi_bjellqvist(cleaved_seq)

        if order_no == 2:
            rec = af3_scores[(2, "N", 0, "apo3x")]
            stalk_ok = f"{rec['n_intact_stalk']}/{rec['n_models']} ({rec['verdict']}, N-SUMO L=0)"
            stalk_ipae: Any = float(rec["median_stalk_ipae"])
        elif is_trimer:
            rec = af3_scores[(order_no, "C", 4, "apo3x")]
            stalk_ok = f"{rec['n_intact_stalk']}/{rec['n_models']} ({rec['verdict']}, C-SUMO L=4)"
            stalk_ipae = float(rec["median_stalk_ipae"])
        else:
            stalk_ok = "N/A (Monomer)"
            stalk_ipae = "N/A"

        # High-salt + glycerol recommendation for MCMC6h trimers (#14, #18, #22) and hydrophobic-core #10
        if order_no in (10, 14, 18, 22):
            rec_buffer = "50 mM Tris-HCl pH 8.0, 300-500 mM NaCl, 5-10% glycerol, 0.5 mM TCEP"
        elif order_no == 2:
            rec_buffer = "50 mM Tris-HCl pH 8.0, 300 mM NaCl, 0.5 mM TCEP (+ EDTA-free PI & 1 mM PMSF at lysis)"
        else:
            rec_buffer = "50 mM Tris-HCl pH 8.0, 300 mM NaCl, 0.5 mM TCEP"

        # Arm Category formatted cleanly
        if order_no == 1:
            arm_cat = "Arm 1: Control (+) Monomer"
        elif order_no == 2:
            arm_cat = "Arm 2: Control (Trimer PoC)"
        elif is_trimer:
            arm_cat = "Arm 4: PRIORITY #1 Trimer"
        elif order_no in (8, 9, 10, 11):
            arm_cat = f"Arm 3: {priority.replace('Arm 3 (', '').rstrip(')')}"
        else:
            arm_cat = "Arm 3: Matched Monomer"

        extra_notes: list[str] = [map_note]
        if order_no == 2:
            extra_notes.append(
                "Exposed internal KKR/GGVVDKDK rib junction: express at 18 C and lyse on ice with EDTA-free PI + 1 mM PMSF."
            )
        if order_no == 7:
            extra_notes.append(
                "C-term ...GRRDEN-ENLYFQGS junction eliminates prior Dec-2 NGS motif (0 sequons)."
            )
        if order_no in (1, 3, 6, 7, 8):
            h_key = (order_no, "N", 2 if order_no == 1 else 0, "holo_1x")
            if h_key in af3_scores:
                h_rec = af3_scores[h_key]
                extra_notes.append(
                    f"AF3 monomer holo_1x checked ({h_rec['n_3gal_bound']}/{h_rec['n_models']} Gal bound, head_gal_ipTM={h_rec['median_head_gal_iptm']})."
                )
        if src["md_status"].strip() not in ("N/A (monomer/control)", ""):
            extra_notes.append(src["md_status"].strip())
        else:
            extra_notes.append(src["af3_metrics"].strip())

        rows.append(
            {
                "Order_No": order_no,
                "External_Name": ext_name,
                "Legacy_Dec2_Name": legacy_name,
                "Internal_ID": internal_id,
                "Arm_Category": arm_cat,
                "Matched_Pair_ID": MATCHED_PAIR_MAP[order_no],
                "Oligomer_State": oligomer_state,
                "Tag_Orientation": tag_orientation,
                "Cleavage_Enzyme": cleavage_enzyme,
                "Cleavage_Site": cleavage_site,
                "Full_Expression_AA_Sequence": full_seq,
                "Full_Len_aa": len(full_seq),
                "Full_MW_kDa": full_mw_kda,
                "Full_pI": full_pi,
                "Cleaved_Mature_AA_Sequence": cleaved_seq,
                "Cleaved_Len_aa": len(cleaved_seq),
                "Cleaved_MW_kDa": cleaved_mw_kda,
                "Cleaved_pI": cleaved_pi,
                "Uncleaved_Oligomer_MW_kDa": uncleaved_oligo_mw_kda,
                "Cleaved_Oligomer_MW_kDa": cleaved_oligo_mw_kda,
                "Cys_Count": int(src["n_cys"]),
                "DeNovo_Pro_Count": int(src["n_denovo_pro"]),
                "AF3_SUMO_Apo3x_Stalk_OK": stalk_ok,
                "AF3_SUMO_Apo3x_Stalk_iPAE": stalk_ipae,
                "Recommended_Cleavage_Buffer": rec_buffer,
                "WetLab_Notes": " | ".join(extra_notes),
            }
        )

    return rows


def write_tsv(rows: list[dict[str, Any]]) -> None:
    fmt2_cols = {
        "Full_MW_kDa",
        "Full_pI",
        "Cleaved_MW_kDa",
        "Cleaved_pI",
        "Uncleaved_Oligomer_MW_kDa",
        "Cleaved_Oligomer_MW_kDa",
    }
    with OUT_TSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET1_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for r in rows:
            out_r = {k: (f"{v:.2f}" if k in fmt2_cols else v) for k, v in r.items()}
            writer.writerow(out_r)


def write_fastas(rows: list[dict[str, Any]]) -> None:
    with FULL_FASTA_PATH.open("w") as f:
        for r in rows:
            hdr = (
                f">{r['External_Name']} | Order_No={r['Order_No']:02d} | "
                f"Cleavage_Enzyme={r['Cleavage_Enzyme']} | Full_MW_kDa={r['Full_MW_kDa']:.2f} | "
                f"Len={r['Full_Len_aa']}aa | Legacy={r['Legacy_Dec2_Name']}"
            )
            f.write(hdr + "\n")
            seq = r["Full_Expression_AA_Sequence"]
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")

    with CLEAVED_FASTA_PATH.open("w") as f:
        for r in rows:
            hdr = (
                f">{r['External_Name']}_cleaved | Order_No={r['Order_No']:02d} | "
                f"Cleavage_Enzyme={r['Cleavage_Enzyme']} | Cleaved_MW_kDa={r['Cleaved_MW_kDa']:.2f} | "
                f"Len={r['Cleaved_Len_aa']}aa | Oligomer_MW_kDa={r['Cleaved_Oligomer_MW_kDa']:.2f}"
            )
            f.write(hdr + "\n")
            seq = r["Cleaved_Mature_AA_Sequence"]
            for i in range(0, len(seq), 80):
                f.write(seq[i : i + 80] + "\n")


def estimate_row_height(values: list[Any], col_widths: list[float], min_h: float = 20.0) -> float:
    max_lines = 1
    for val, w in zip(values, col_widths):
        if val is None:
            continue
        s = str(val)
        eff_w = max(w - 2.0, 8.0)
        lines = 0
        for part in s.split("\n"):
            lines += max(1, math.ceil(len(part) / eff_w))
        max_lines = max(max_lines, lines)
    return max(min_h, max_lines * 14.5 + 6.0)


def write_excel(rows: list[dict[str, Any]]) -> None:
    wb = openpyxl.Workbook()

    thin_side = Side(border_style="thin", color="D1D5DB")
    med_bottom = Side(border_style="medium", color="1E3A5F")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    header_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=med_bottom)

    # Color palette
    fill_navy = PatternFill("solid", fgColor="1E3A5F")
    fill_teal = PatternFill("solid", fgColor="0F5156")
    fill_purple = PatternFill("solid", fgColor="4A356B")
    fill_subhdr = PatternFill("solid", fgColor="E2E8F0")

    fill_ctrl = PatternFill("solid", fgColor="FEF9E7")
    fill_mono = PatternFill("solid", fgColor="FFFFFF")
    fill_mono_alt = PatternFill("solid", fgColor="F8FAFC")
    fill_tri = PatternFill("solid", fgColor="EFF6FF")

    fill_ulp1 = PatternFill("solid", fgColor="DBEAFE")
    font_ulp1 = Font(name="Calibri", size=10.5, bold=True, color="1E40AF")

    fill_tev = PatternFill("solid", fgColor="D1FAE5")
    font_tev = Font(name="Calibri", size=10.5, bold=True, color="065F46")

    fill_pass = PatternFill("solid", fgColor="DCFCE7")
    font_pass = Font(name="Calibri", size=10.5, bold=True, color="166534")

    font_hdr = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    font_subhdr = Font(name="Calibri", size=10.5, bold=True, color="0F172A")
    font_data = Font(name="Calibri", size=10.5, bold=False, color="111827")
    font_bold = Font(name="Calibri", size=10.5, bold=True, color="111827")
    font_mono = Font(name="Consolas", size=9.5, bold=False, color="111827")

    # =========================================================================
    # Sheet 1: Gene_Synthesis_Order
    # =========================================================================
    ws1 = wb.active
    ws1.title = "Gene_Synthesis_Order"
    ws1.views.sheetView[0].showGridLines = True
    ws1.freeze_panes = "C2"
    ws1.auto_filter.ref = f"A1:{get_column_letter(len(SHEET1_COLUMNS))}{len(rows) + 1}"

    ws1.append(SHEET1_COLUMNS)
    for c_idx in range(1, len(SHEET1_COLUMNS) + 1):
        cell = ws1.cell(1, c_idx)
        cell.font = font_hdr
        cell.fill = fill_navy
        cell.border = header_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws1.row_dimensions[1].height = 34

    seq_cols = {"Full_Expression_AA_Sequence", "Cleaved_Mature_AA_Sequence"}
    center_cols = {
        "Order_No",
        "Oligomer_State",
        "Cleavage_Enzyme",
        "Cleavage_Site",
        "Full_Len_aa",
        "Full_MW_kDa",
        "Full_pI",
        "Cleaved_Len_aa",
        "Cleaved_MW_kDa",
        "Cleaved_pI",
        "Uncleaved_Oligomer_MW_kDa",
        "Cleaved_Oligomer_MW_kDa",
        "Cys_Count",
        "DeNovo_Pro_Count",
        "AF3_SUMO_Apo3x_Stalk_iPAE",
    }
    wrap_cols = {
        "Arm_Category",
        "Tag_Orientation",
        "AF3_SUMO_Apo3x_Stalk_OK",
        "Recommended_Cleavage_Buffer",
        "WetLab_Notes",
    }

    for r_idx, r in enumerate(rows, start=2):
        row_vals = [r[col] for col in SHEET1_COLUMNS]
        ws1.append(row_vals)
        is_ctrl = r["Order_No"] in (1, 2)
        is_tri = r["Oligomer_State"] == "Trimer"
        row_fill = fill_ctrl if is_ctrl else (fill_tri if is_tri else (fill_mono if r_idx % 2 == 0 else fill_mono_alt))

        for c_idx, col_name in enumerate(SHEET1_COLUMNS, start=1):
            cell = ws1.cell(r_idx, c_idx)
            cell.border = cell_border
            cell.fill = row_fill
            cell.font = font_bold if col_name in ("Order_No", "External_Name") else (font_mono if col_name in seq_cols else font_data)

            if col_name == "Cleavage_Enzyme":
                if r[col_name] == "Ulp1":
                    cell.fill = fill_ulp1
                    cell.font = font_ulp1
                else:
                    cell.fill = fill_tev
                    cell.font = font_tev
            elif col_name == "AF3_SUMO_Apo3x_Stalk_OK" and "PASS" in str(r[col_name]):
                cell.fill = fill_pass
                cell.font = font_pass

            if col_name in (
                "Full_MW_kDa",
                "Full_pI",
                "Cleaved_MW_kDa",
                "Cleaved_pI",
                "Uncleaved_Oligomer_MW_kDa",
                "Cleaved_Oligomer_MW_kDa",
            ):
                cell.number_format = "0.00"

            horiz = "center" if col_name in center_cols else "left"
            cell.alignment = Alignment(
                horizontal=horiz,
                vertical="center",
                wrap_text=(col_name in wrap_cols),
            )

    # Autofit column widths for Sheet 1
    col_widths_1: list[float] = []
    for c_idx, col_name in enumerate(SHEET1_COLUMNS, start=1):
        max_len = len(col_name)
        for r in rows:
            val_str = str(r[col_name])
            max_len = max(max_len, len(val_str))
        if col_name in seq_cols:
            w = 46.0
        elif col_name == "WetLab_Notes":
            w = 56.0
        elif col_name == "Recommended_Cleavage_Buffer":
            w = 40.0
        elif col_name == "AF3_SUMO_Apo3x_Stalk_OK":
            w = 28.0
        else:
            w = min(max(float(max_len) + 3.5, 11.0), 38.0)
        ws1.column_dimensions[get_column_letter(c_idx)].width = w
        col_widths_1.append(w)

    for r_idx, r in enumerate(rows, start=2):
        # Only consider wrapped columns + base height when sizing row heights
        wrapped_vals = [
            r[col] if col in wrap_cols else None for col in SHEET1_COLUMNS
        ]
        ws1.row_dimensions[r_idx].height = estimate_row_height(wrapped_vals, col_widths_1, min_h=24.0)

    # =========================================================================
    # Sheet 2: Paired_Assay_Plan
    # =========================================================================
    ws2 = wb.create_sheet("Paired_Assay_Plan")
    ws2.views.sheetView[0].showGridLines = True
    ws2.freeze_panes = "A2"

    by_id = {r["Order_No"]: r for r in rows}
    s2_headers = [
        "Pair / Group",
        "Category",
        "Cleavage_Enzyme",
        "Tag_Orientation & Cleavage_Site",
        "Monomer (# / External_Name / Full->Cleaved MW)",
        "Trimer (# / External_Name / Full->Cleaved 3x MW)",
        "Pair Tag Parity & Scientific Hypothesis",
    ]
    ws2.append(s2_headers)
    for c_idx in range(1, len(s2_headers) + 1):
        cell = ws2.cell(1, c_idx)
        cell.font = font_hdr
        cell.fill = fill_teal
        cell.border = header_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws2.row_dimensions[1].height = 30

    pair_defs = [
        ("Pair 1", "WT Gal-3C Control Pair", 1, 2,
         "Identical N-term His6-SUMO-GS + Ulp1 (...EAHREQIGG | GS) on both #01 and #02; establishes 1x -> 3x avidity baseline on native Gal-3C."),
        ("Pair 2", "De Novo Flexible-Linker Pair", 3, 12,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); tests 1x -> 3x avidity jump on 80-aa MG3_LMP1 core + HL7 + WLT4h (50 ns MD proven: 97.7% 3/3 Gal)."),
        ("Pair 3", "De Novo Rigid-Elbow Pair", 4, 13,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); tests rigid S1a elbow + WLT7h 7-heptad stalk (40 ns MD proven: 99.6% 3/3 Gal)."),
        ("Pair 4", "De Novo Rigid-Elbow Pair", 5, 14,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); benchmarks S1b elbow + MCMC6h 6-heptad stalk vs Pair 3 (WLT7h)."),
        ("Pair 5", "De Novo Circular-Permutant Pair", 6, 15,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); tests circular permutation S2a + Asn-locked HBNet5h (50 ns MD proven: 100% pocket <5 A)."),
        ("Pair 6", "De Novo Circular-Permutant Pair", 7, 16,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); compares compact WLT4h vs HBNet5h (Pair 5) on circular-permutant heads (0 NGS sequons)."),
        ("Pair 7", "Thick-Core Rigid-Elbow Pair", 17, 18,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); tests 108-aa thick-core MG3Db + S1a + MCMC6h (AF3 top gal_ipTM=0.750, apo3x 10/10 iPAE=4.22)."),
        ("Pair 8", "Thick-Core Rigid-Elbow Pair", 19, 20,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); tests 120-aa 3-helix thick-core MG3H3c + S1b + Asn-locked HBNet5h."),
        ("Pair 9", "Thick-Core Rigid-Elbow Pair", 21, 22,
         "Identical C-term ENLYFQGS-SUMO-His6 + TEV (ENLYFQ | GS); head-to-head S1c/MCMC6h vs S1b/HBNet5h (Pair 8) on identical MG3H3c head."),
    ]

    s2_rows: list[list[str]] = []
    for p_name, cat, mo_id, tri_id, hyp in pair_defs:
        mo = by_id[mo_id]
        tri = by_id[tri_id]
        assert mo["Tag_Orientation"] == tri["Tag_Orientation"]
        assert mo["Cleavage_Enzyme"] == tri["Cleavage_Enzyme"]
        assert mo["Cleavage_Site"] == tri["Cleavage_Site"]
        mo_desc = (
            f"#{mo_id:02d} {mo['External_Name']}\n"
            f"Full {mo['Full_MW_kDa']:.2f} -> Cleaved {mo['Cleaved_MW_kDa']:.2f} kDa"
        )
        tri_desc = (
            f"#{tri_id:02d} {tri['External_Name']}\n"
            f"Full 3x {tri['Uncleaved_Oligomer_MW_kDa']:.2f} -> Cleaved 3x {tri['Cleaved_Oligomer_MW_kDa']:.2f} kDa"
        )
        s2_rows.append([
            p_name,
            cat,
            mo["Cleavage_Enzyme"],
            f"{mo['Tag_Orientation']} ({mo['Cleavage_Site']})",
            mo_desc,
            tri_desc,
            hyp,
        ])

    standalone_notes = {
        8: "118-aa 3-helix Mini-Gal3 v2 (holo_1x AF3 10/10 Gal bound, gal_ipTM=0.94); screens intrinsic solubility & 1x Gal baseline.",
        9: "123-aa 3-helix Mini-Gal3 v2 (gal_ipTM=0.717, apo pLDDT 92.08); screens intrinsic solubility & 1x Gal baseline.",
        10: "97-aa diversity bin2 backbone (gal_ipTM=0.647); use 300-500 mM NaCl + 5-10% glycerol.",
        11: "108-aa diversity bin3 backbone (gal_ipTM=0.700); parent head of Pair 7 (#17/#18).",
    }
    for idx_s, s_num in enumerate((8, 9, 10, 11), start=1):
        mo = by_id[s_num]
        s2_rows.append([
            f"Standalone {idx_s}",
            "Thick-Core Monomer Only",
            mo["Cleavage_Enzyme"],
            f"{mo['Tag_Orientation']} ({mo['Cleavage_Site']})",
            f"#{s_num:02d} {mo['External_Name']}\nFull {mo['Full_MW_kDa']:.2f} -> Cleaved {mo['Cleaved_MW_kDa']:.2f} kDa",
            "None in Round 1 (monomer-only screen)",
            standalone_notes[s_num],
        ])

    for r_idx, vals in enumerate(s2_rows, start=2):
        ws2.append(vals)
        is_ctrl = r_idx == 2
        row_fill = fill_ctrl if is_ctrl else (fill_mono if r_idx % 2 == 0 else fill_mono_alt)
        for c_idx in range(1, len(s2_headers) + 1):
            cell = ws2.cell(r_idx, c_idx)
            cell.border = cell_border
            cell.fill = row_fill
            cell.font = font_bold if c_idx == 1 else font_data
            if c_idx == 3:
                if vals[2] == "Ulp1":
                    cell.fill = fill_ulp1
                    cell.font = font_ulp1
                else:
                    cell.fill = fill_tev
                    cell.font = font_tev
            cell.alignment = Alignment(
                horizontal="center" if c_idx in (1, 3) else "left",
                vertical="center",
                wrap_text=True,
            )

    # Triage table on Sheet 2
    triage_start = len(s2_rows) + 3
    triage_hdr = [
        "3-Step Wet-Lab Triage Workflow",
        "Assay Method",
        "Target / Comparison",
        "Pass Gate & Decision Rule",
    ]
    for c_idx, h in enumerate(triage_hdr, start=1):
        cell = ws2.cell(triage_start, c_idx, h)
        cell.font = font_hdr
        cell.fill = fill_teal
        cell.border = header_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws2.row_dimensions[triage_start].height = 26

    min_clv_mo_mw = min(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Monomer")
    max_clv_mo_mw = max(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Monomer")
    min_clv_tri_mw = min(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Trimer")
    max_clv_tri_mw = max(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Trimer")

    triage_rows = [
        [
            "Step 1: Uncleaved QC + Cleavage + SEC",
            "SDS-PAGE, anti-His WB, Ni-NTA IMAC, Ulp1/TEV cleavage + reverse-IMAC, analytical SEC",
            "All 22 constructs (13 Monomers, 9 Trimers)",
            f"Verify uncleaved monomer/trimer expression via anti-His WB; cleave with Ulp1 (#01-#02) or TEV (#03-#22) + reverse-IMAC; confirm clean tagless ~1x Mo ({min_clv_mo_mw:.2f}-{max_clv_mo_mw:.2f} kDa) or ~3x Tri ({min_clv_tri_mw:.2f}-{max_clv_tri_mw:.2f} kDa) SEC peak.",
        ],
        [
            "Step 2: N-Glycan Engagement Gate",
            "BLI / SPR / ELISA titration of tagless cleaved binders + matched Tri vs Mo avidity check",
            "WT Factor C (Run 1, 9.7% A3G3F at N624) vs Deglycosylated / Sugar-free Factor C",
            "Cleaved binder must bind WT Factor C while remaining silent on sugar-free/PNGase-F Factor C; each matched Trimer must show clear avidity gain over its identically cleaved Monomer partner.",
        ],
        [
            "Step 3: A3G3F Glycoform Specificity",
            "Differential BLI / SPR / ELISA across natural Factor C production lots",
            "Run 1 Factor C (9.7% A3G3F at N624) vs Run 2 Factor C (0% A3G3F at N624)",
            "Preferential binding to Run 1 (9.7% A3G3F) over Run 2 (0% A3G3F) proves true multi-antennary tri-Gal (A3G3F) avidity discrimination over G0/G1/G2 decoys.",
        ],
    ]
    for offset, tvals in enumerate(triage_rows, start=1):
        rr = triage_start + offset
        for c_idx, val in enumerate(tvals, start=1):
            cell = ws2.cell(rr, c_idx, val)
            cell.border = cell_border
            cell.fill = fill_mono if offset % 2 == 1 else fill_mono_alt
            cell.font = font_bold if c_idx == 1 else font_data
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    col_widths_2 = [14.0, 26.0, 16.0, 34.0, 38.0, 42.0, 56.0]
    for c_idx, w in enumerate(col_widths_2, start=1):
        ws2.column_dimensions[get_column_letter(c_idx)].width = w

    for r_idx, vals in enumerate(s2_rows, start=2):
        ws2.row_dimensions[r_idx].height = estimate_row_height(vals, col_widths_2, min_h=30.0)
    for offset, tvals in enumerate(triage_rows, start=1):
        ws2.row_dimensions[triage_start + offset].height = estimate_row_height(
            tvals, col_widths_2[:4], min_h=34.0
        )

    # =========================================================================
    # Sheet 3: Expression_Cleavage_Protocol
    # =========================================================================
    ws3 = wb.create_sheet("Expression_Cleavage_Protocol")
    ws3.views.sheetView[0].showGridLines = True
    ws3.freeze_panes = "A2"

    s3_headers = [
        "Workflow Stage",
        "Parameter / Scope",
        "Bench Specification (E. coli BL21(DE3))",
        "Critical Construct-Specific Notes & Rationale",
    ]
    ws3.append(s3_headers)
    for c_idx in range(1, len(s3_headers) + 1):
        cell = ws3.cell(1, c_idx)
        cell.font = font_hdr
        cell.fill = fill_purple
        cell.border = header_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws3.row_dimensions[1].height = 30

    min_full_pi = min(r["Full_pI"] for r in rows)
    max_full_pi = max(r["Full_pI"] for r in rows)
    min_full_mo_mw = min(r["Uncleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Monomer")
    max_full_mo_mw = max(r["Uncleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Monomer")
    min_full_tri_mw = min(r["Uncleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Trimer")
    max_full_tri_mw = max(r["Uncleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Trimer")
    min_clv_mo_mw = min(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Monomer")
    max_clv_mo_mw = max(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Monomer")
    min_clv_tri_mw = min(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Trimer")
    max_clv_tri_mw = max(r["Cleaved_Oligomer_MW_kDa"] for r in rows if r["Oligomer_State"] == "Trimer")

    s3_rows = [
        [
            "(a) AA-Only Gene Synthesis",
            "Vendor Codon Optimization & Cloning",
            "Submit ONLY Full_Expression_AA_Sequence (amino-acid sequences; zero DNA sequences provided). Vendor codon-optimizes for E. coli BL21(DE3) and clones into standard T7 cytoplasmic vector (e.g., pET-28a/pET-29b) with an immediate stop codon.",
            "All 22 sequences already begin with M and include exact His6-SUMO tags and cleavage sites. Do NOT add extra vector His6/SUMO/GST/MBP tags. 0 Cys, 0 de novo Pro, and 0 N-X-[S/T] sequons across all 22 constructs.",
        ],
        [
            "(a) Zero-Confounding Tag Architecture",
            "N-SUMO (#01-#02) vs C-TEV-SUMO (#03-#22)",
            "Pair #01 <-> #02 carries N-term MHHHHHHGS-SMT3_98-GS (Ulp1 cleavable). All 20 Mini-Gal3 constructs (#03-#22: 8 matched pairs + 4 standalone monomers) carry C-term ENLYFQGS-SMT3_98-GSHHHHHH (TEV cleavable).",
            "Every matched Monomer <-> Trimer pair uses the exact same tag orientation, linker, and protease, eliminating tag/enzyme confounding. #01 uses GS before P1'=Pro to prevent Ulp1 cleavage block; #03-#22 keep C-term SUMO away from the N-terminal glycan-binding face.",
        ],
        [
            "(b) Expression & Uncleaved IMAC / WB / SEC",
            "Induction, Lysis & Uncleaved QC",
            f"Express in BL21(DE3) at 18 C (0.1-0.2 mM IPTG, 16-18 h). Lyse strictly on ice with EDTA-free protease inhibitor cocktail + 1 mM PMSF. Capture by Ni-NTA IMAC (uncleaved pI = {min_full_pi:.2f}-{max_full_pi:.2f}). Verify expression via anti-His WB/SDS-PAGE and analytical SEC: uncleaved Mo = {min_full_mo_mw:.2f}-{max_full_mo_mw:.2f} kDa, uncleaved 3x Tri = {min_full_tri_mw:.2f}-{max_full_tri_mw:.2f} kDa.",
            "CRITICAL for #02 (exposed internal KKR/GGVVDKDK rib junction): keep cold with EDTA-free PI + PMSF. High-salt buffer (300-500 mM NaCl + 5-10% glycerol) recommended for MCMC6h trimers (#14, #18, #22) and #10.",
        ],
        [
            "(c) Cleavage Buffer & Enzyme Choice",
            "Ulp1 (#01-#02) vs TEV (#03-#22) + Reverse-IMAC",
            "Dialyze/desalt into 50 mM Tris-HCl pH 8.0, 300 mM NaCl, 0.5 mM TCEP (+ 5-10% glycerol for #10, #14, #18, #22). Digest #01-#02 with His6-Ulp1 (1:50-1:100 w/w, 4 C overnight or 2 h at 20 C); digest #03-#22 with His6-TEV (1:20-1:50 w/w, 4 C overnight). Remove cleaved His6-SUMO, protease, and uncut protein by reverse Ni-NTA IMAC (collect flow-through).",
            "pH 8.0 keeps cleaved #12-#14 (ProtParam pI 6.62-6.65; EMBOSS pI ~7.6) cleanly soluble; 0.5 mM TCEP activates Ulp1/TEV cysteine proteases without stripping Ni-NTA. Confirm complete cleavage by SDS-PAGE and monodispersity by analytical SEC (cleaved Mo = "
            + f"{min_clv_mo_mw:.2f}-{max_clv_mo_mw:.2f} kDa; cleaved 3x Tri = {min_clv_tri_mw:.2f}-{max_clv_tri_mw:.2f} kDa). Note E. coli MetAP removes M before S/A (#03-#05, #08-#14, #17-#22) and retains M before D (#06, #07, #15, #16).",
        ],
        [
            "(d) Cleaved Binding Assay",
            "3-Way Factor C Glycoform & Avidity Screen",
            "Assay purified, tagless cleaved binders (BLI / SPR / ELISA) side-by-side against: (1) WT glycosylated Factor C (Run 1, 9.7% A3G3F at N624), (2) Run 2 Factor C (0% A3G3F at N624), and (3) deglycosylated / sugar-free Factor C.",
            "Pass criteria: (1) Strong binding to Run 1 WT Factor C; (2) minimal/no binding to sugar-free Factor C (rules out nonspecific stickiness); (3) clear Run 1 > Run 2 preference (proves A3G3F tri-Gal specificity); (4) matched Tri > Mo avidity jump across all 9 pairs.",
        ],
    ]

    for r_idx, vals in enumerate(s3_rows, start=2):
        ws3.append(vals)
        row_fill = fill_mono if r_idx % 2 == 0 else fill_mono_alt
        for c_idx in range(1, len(s3_headers) + 1):
            cell = ws3.cell(r_idx, c_idx)
            cell.border = cell_border
            cell.fill = row_fill
            cell.font = font_bold if c_idx == 1 else font_data
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    col_widths_3 = [26.0, 28.0, 56.0, 56.0]
    for c_idx, w in enumerate(col_widths_3, start=1):
        ws3.column_dimensions[get_column_letter(c_idx)].width = w
    for r_idx, vals in enumerate(s3_rows, start=2):
        ws3.row_dimensions[r_idx].height = estimate_row_height(vals, col_widths_3, min_h=40.0)

    wb.save(XLSX_PATH)


def parse_fasta(path: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    hdr: str | None = None
    buf: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if hdr is not None:
                entries.append((hdr, "".join(buf)))
            hdr = line[1:]
            buf = []
        else:
            buf.append(line)
    if hdr is not None:
        entries.append((hdr, "".join(buf)))
    return entries


def verify_all() -> None:
    # 1. Read back TSV
    with OUT_TSV_PATH.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        tsv_cols = reader.fieldnames
        tsv_rows = list(reader)
    assert tsv_cols == SHEET1_COLUMNS, f"TSV columns mismatch: {tsv_cols}"
    assert len(tsv_rows) == 22, f"Expected 22 TSV rows, got {len(tsv_rows)}"

    # 2. Read back Excel Sheet 1
    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)
    assert wb.sheetnames == [
        "Gene_Synthesis_Order",
        "Paired_Assay_Plan",
        "Expression_Cleavage_Protocol",
    ], f"Unexpected sheets: {wb.sheetnames}"
    ws1 = wb["Gene_Synthesis_Order"]
    xlsx_cols = [ws1.cell(1, c).value for c in range(1, ws1.max_column + 1)]
    assert xlsx_cols == SHEET1_COLUMNS, f"XLSX columns mismatch: {xlsx_cols}"
    assert ws1.max_row == 23, f"Expected 23 rows in Sheet 1, got {ws1.max_row}"

    # 3. Read back both FASTAs
    full_fasta = parse_fasta(FULL_FASTA_PATH)
    clv_fasta = parse_fasta(CLEAVED_FASTA_PATH)
    assert len(full_fasta) == 22, f"Expected 22 full FASTA entries, got {len(full_fasta)}"
    assert len(clv_fasta) == 22, f"Expected 22 cleaved FASTA entries, got {len(clv_fasta)}"

    # 4. Cell-for-cell comparison across .xlsx, .tsv, and .fasta
    for i, tsv_r in enumerate(tsv_rows):
        excel_row_idx = i + 2
        for c_idx, col_name in enumerate(SHEET1_COLUMNS, start=1):
            x_val = ws1.cell(excel_row_idx, c_idx).value
            t_val = tsv_r[col_name]
            if isinstance(x_val, (int, float)) and t_val != "N/A":
                assert math.isclose(float(x_val), float(t_val), rel_tol=0.0, abs_tol=1e-9), (
                    f"Mismatch at row {excel_row_idx} col {col_name}: xlsx={x_val} vs tsv={t_val}"
                )
            else:
                assert str(x_val) == str(t_val), (
                    f"Mismatch at row {excel_row_idx} col {col_name}: xlsx={x_val!r} vs tsv={t_val!r}"
                )

        f_hdr, f_seq = full_fasta[i]
        c_hdr, c_seq = clv_fasta[i]
        assert f_hdr.startswith(tsv_r["External_Name"] + " "), f"FASTA header mismatch: {f_hdr}"
        assert tsv_r["Cleavage_Enzyme"] in f_hdr, f"Cleavage_Enzyme missing from FASTA hdr: {f_hdr}"
        assert f"{float(tsv_r['Full_MW_kDa']):.2f}" in f_hdr, f"Full_MW_kDa missing from FASTA hdr: {f_hdr}"
        assert f_seq == tsv_r["Full_Expression_AA_Sequence"], f"Full FASTA seq mismatch on #{i+1}"
        assert c_hdr.startswith(tsv_r["External_Name"] + "_cleaved "), f"Cleaved FASTA hdr mismatch: {c_hdr}"
        assert c_seq == tsv_r["Cleaved_Mature_AA_Sequence"], f"Cleaved FASTA seq mismatch on #{i+1}"

    # 5. Sequence hygiene & biophysical assertions across all 22 constructs
    for r in tsv_rows:
        order_no = int(r["Order_No"])
        full_seq = r["Full_Expression_AA_Sequence"]
        clv_seq = r["Cleaved_Mature_AA_Sequence"]

        assert full_seq.startswith("M"), f"#{order_no} does not start with M"
        assert set(full_seq) <= STANDARD_AA, f"#{order_no} non-standard AA in full_seq"
        assert set(clv_seq) <= STANDARD_AA, f"#{order_no} non-standard AA in clv_seq"
        assert "C" not in full_seq and int(r["Cys_Count"]) == 0, f"#{order_no} contains Cys"
        assert int(r["DeNovo_Pro_Count"]) == 0, f"#{order_no} has DeNovo_Pro_Count != 0"
        assert full_seq.count("HHHHHH") == 1, f"#{order_no} double/missing His6: {full_seq.count('HHHHHH')}"
        assert SEQUON_RE.findall(full_seq) == [], f"#{order_no} full_seq has N-X-[S/T]: {SEQUON_RE.findall(full_seq)}"
        assert SEQUON_RE.findall(clv_seq) == [], f"#{order_no} clv_seq has N-X-[S/T]: {SEQUON_RE.findall(clv_seq)}"

        if r["Cleavage_Enzyme"] == "Ulp1":
            assert not clv_seq.startswith("P"), f"#{order_no} has P1'=Pro Ulp1 block"
            assert full_seq.count("EQIGG") == 1, f"#{order_no} unexpected internal EQIGG count={full_seq.count('EQIGG')}"
            assert full_seq.count("ENLYFQ") == 0, f"#{order_no} unexpected ENLYFQ"
        else:
            assert r["Cleavage_Enzyme"] == "TEV"
            assert full_seq.count("ENLYFQ") == 1, f"#{order_no} unexpected internal ENLYFQ count={full_seq.count('ENLYFQ')}"
            assert full_seq.count("EQIGG") == 1, f"#{order_no} unexpected internal EQIGG in SMT3_98 count={full_seq.count('EQIGG')}"
            assert clv_seq.count("ENLYFQ") == 1, f"#{order_no} clv_seq ENLYFQ count != 1"

        # Verify no DNA sequences anywhere (every sequence contains non-ACGT amino acids)
        assert not (set(full_seq) <= {"A", "C", "G", "T", "N"}), f"#{order_no} looks like DNA!"

    # Also verify no DNA columns or DNA strings exist in TSV/XLSX headers or Sheet 3
    all_headers = [c.lower() for c in SHEET1_COLUMNS]
    assert not any("dna" in h or "codon" in h for h in all_headers), "DNA column found!"

    # 6. Matched pairs parity assertion (9/9 pairs)
    by_no = {int(r["Order_No"]): r for r in tsv_rows}
    pairs = [(1, 2), (3, 12), (4, 13), (5, 14), (6, 15), (7, 16), (17, 18), (19, 20), (21, 22)]
    for mo_no, tri_no in pairs:
        mo, tri = by_no[mo_no], by_no[tri_no]
        assert mo["Tag_Orientation"] == tri["Tag_Orientation"], f"Tag mismatch in pair {mo_no}<->{tri_no}"
        assert mo["Cleavage_Enzyme"] == tri["Cleavage_Enzyme"], f"Enzyme mismatch in pair {mo_no}<->{tri_no}"
        assert mo["Cleavage_Site"] == tri["Cleavage_Site"], f"Site mismatch in pair {mo_no}<->{tri_no}"
        assert mo["Matched_Pair_ID"] == tri["Matched_Pair_ID"], f"Pair ID mismatch in pair {mo_no}<->{tri_no}"

    # Verify Sheet 2 & Sheet 3 exist and have expected row counts
    ws2 = wb["Paired_Assay_Plan"]
    ws3 = wb["Expression_Cleavage_Protocol"]
    assert ws2.max_row >= 18
    assert ws3.max_row == 6

    print("ALL_ASSERTIONS_PASSED")
    print(f"  22/22 rows match cell-for-cell across XLSX, TSV, and both FASTAs")
    print(f"  22/22 start with M; 0/22 Cys; 0/22 de novo Pro; 22/22 count('HHHHHH') == 1")
    print(f"  0/22 N-X-[S/T] sequons (full & cleaved); 0/22 P1'=Pro Ulp1 blocks")
    print(f"  0/22 internal cryptic ENLYFQ/EQIGG (Ulp1: EQIGG=1, ENLYFQ=0; TEV: ENLYFQ=1, SMT3_98 EQIGG=1); 0/22 DNA sequences")
    print(f"  9/9 matched pairs (#01<->#02, #03<->#12..#21<->#22) identical Tag_Orientation, Cleavage_Enzyme, Cleavage_Site")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    write_tsv(rows)
    write_fastas(rows)
    write_excel(rows)
    verify_all()


if __name__ == "__main__":
    main()
