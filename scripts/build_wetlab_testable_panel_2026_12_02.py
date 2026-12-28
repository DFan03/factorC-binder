#!/usr/bin/env python3
"""Build the PI's 4-Arm Wet-Lab Testable Ordering Package (2026-12-02).

Strictly extracts every protein sequence verbatim from verified AF3/MD JSONs
on disk (zero hand-typed sequences), verifies biophysical hygiene gates
(n_cys == 0, n_denovo_pro == 0, n_sequons == 0 on bare sequences, exact lengths,
and exact monomer-vs-trimer sequence matching), and writes:
  1. wetlab_testable_panel_2026-12-02.tsv
  2. wetlab_testable_panel_2026-12-02.fasta
  3. WETLAB_ORDERING_SUMMARY_2026-12-02.md
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HIS6_CTERM_TAG = "GSHHHHHH"
HIS6_NTERM_TAG = "MHHHHHHGS"
SEQUON_RE = re.compile(r"(?=(N[^P][ST]))")

# Average residue molecular weights (Da) + H2O (18.015 Da) for quick wet-lab MW estimate.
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


@dataclass(frozen=True)
class ConstructSpec:
    order_index: int
    construct_id: str
    arm: str
    arm_label: str
    priority: str
    source_cand_id: str
    source_json_rel: str
    chain_id: str
    expected_len: int
    free_terminus: str  # "C-term" or "N-term"
    tag_scheme: str
    matched_parent_id: str | None = None
    matched_position: str | None = None  # "prefix" or "suffix"
    cross_check_json_rel: str | None = None
    cross_check_chain_id: str | None = None
    tsv_summary_rel: str | None = None
    tsv_key_col: str = "cand_id"
    tsv_key_val: str | None = None
    md_summary_rel: str | None = None
    pse_folder_rels: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""


WT_GAL3C_REF_JSON_REL = (
    "glyco_binders/runs/mini_gal3_v2_pilot/stage1_monomer/af3_out_colab/"
    "mg3v2_pilot_stage1_apo_s02/val_af3/ctl_pos_wt_gal3c_apo/"
    "ctl_pos_wt_gal3c_apo_data.json"
)


CONSTRUCT_SPECS: tuple[ConstructSpec, ...] = (
    # --- Arm 1: Positive Control ---
    ConstructSpec(
        order_index=1,
        construct_id="arm1_wt_gal3c_monomer",
        arm="Arm 1",
        arm_label="Positive Control (Single WT Gal-3C C173S)",
        priority="Control (+)",
        source_cand_id="ctl_pos_wt_gal3c_apo",
        source_json_rel=WT_GAL3C_REF_JSON_REL,
        chain_id="A",
        expected_len=138,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        cross_check_json_rel=(
            "glyco_binders/runs/wave16b_wt_n174_homotrimer/af3_out_colab/"
            "w16b_wt_n174_gal3c_c173s_h9/val_af3/"
            "w14c_tb_gal3_wt_h9_cctri_pos_n624_a3g3f_s101/"
            "w14c_tb_gal3_wt_h9_cctri_pos_n624_a3g3f_s101_data.json"
        ),
        cross_check_chain_id="B",
        tsv_summary_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1_monomer/"
            "stage1_apo_scored.tsv"
        ),
        tsv_key_val="ctl_pos_wt_gal3c_apo",
        pse_folder_rels=(
            "glyco_binders/results/linker_sweetspot_pses_2026-12-01",
        ),
        notes="Native human Gal-3C (C173S, 0 Cys, 10 native Pro in lectin fold); matches w14c_tb_gal3_wt head prefix.",
    ),
    # --- Arm 2: Multivalent PoC ---
    ConstructSpec(
        order_index=2,
        construct_id="arm2_wt_gal3c_s1_rib_bb07_sol02",
        arm="Arm 2",
        arm_label="Multivalent PoC (Trimer WT Gal-3C)",
        priority="Control (Trimer PoC)",
        source_cand_id="wt_gal3c_s1_rib_bb07_sol02",
        source_json_rel=(
            "glyco_binders/runs/wt_gal3c_trimer_s1/af3_out_colab/"
            "wt_gal3c_s1_stage2_holo_s01/val_af3/"
            "wtgal3c_s1_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_pos_n624_a3g3f_s101/"
            "wtgal3c_s1_wt_gal3c_s1_rib_bb07_sol02_hbnet5h_pos_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=215,
        free_terminus="N-term",
        tag_scheme="N-term MHHHHHHGS",
        matched_parent_id="arm1_wt_gal3c_monomer",
        matched_position="suffix",
        tsv_summary_rel="glyco_binders/runs/wt_gal3c_trimer_s1/stage2_summary.tsv",
        tsv_key_val="wt_gal3c_s1_rib_bb07_sol02",
        pse_folder_rels=(
            "glyco_binders/results/wt_gal3c_s1_trimer_2026-12-01",
        ),
        notes=(
            "8/10 intact, 3/3 Gal, gal_iptm=0.643, 0 clashes, 0.062 A splay. "
            "Free terminus is N-term -> direct N-term MHHHHHHGS tag (drop N-SUMO; avoids MGSSHHHHHH +178 Da gluconoylation in BL21 & eliminates Ulp1 cleavage / reverse-IMAC; do NOT add C-term His6). "
            "Exposed internal KKR / GGVVDKDK rib junction: express in BL21(DE3) at 18 C and lyse on ice with EDTA-free protease inhibitor cocktail + 1 mM PMSF."
        ),
    ),
    # --- Arm 3: Single Mini-Gal-3C Matched Monomers ---
    ConstructSpec(
        order_index=3,
        construct_id="arm3_single_104_m01",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Matched Monomer)",
        source_cand_id="ctl_wt_104_m01",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_af3_out_colab/"
            "fht_stage1a_apo_w1_s01/val_af3/ctl_wt_104_m01_apo_1x_s101/"
            "ctl_wt_104_m01_apo_1x_s101_data.json"
        ),
        chain_id="A",
        expected_len=80,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_summary.tsv"
        ),
        tsv_key_val="ctl_wt_104_m01",
        pse_folder_rels=(
            "glyco_binders/results/md_completed_50ns_2026-12-01",
            "glyco_binders/results/linker_sweetspot_pses_2026-12-01",
        ),
        notes="80 aa core head of arm4_trimer_104_m01_h7_cctri (helical bundle chopped off).",
    ),
    ConstructSpec(
        order_index=4,
        construct_id="arm3_single_s1_bb08_sol01",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Matched Monomer)",
        source_cand_id="s1_elbow_10_14_bb08_sol01",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_af3_out_colab/"
            "fht_stage1a_apo_w1_s01/val_af3/"
            "s1_elbow_10_14_bb08_sol01_headonly_apo_1x_s101/"
            "s1_elbow_10_14_bb08_sol01_headonly_apo_1x_s101_data.json"
        ),
        chain_id="A",
        expected_len=93,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_summary.tsv"
        ),
        tsv_key_val="s1_elbow_10_14_bb08_sol01",
        pse_folder_rels=(
            "glyco_binders/results/stage2_6h7h_af3_trimers_2026-12-01",
            "glyco_binders/results/stage2_af3_trimers_2026-12-01",
        ),
        notes="93 aa head+elbow of arm4_trimer_s1_bb08_sol01_cctri7h (helical bundle chopped off).",
    ),
    ConstructSpec(
        order_index=5,
        construct_id="arm3_single_s1_bb06_sol02",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Matched Monomer)",
        source_cand_id="s1_elbow_10_14_bb06_sol02",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_af3_out_colab/"
            "fht_stage1a_apo_w1_s03/val_af3/"
            "s1_elbow_10_14_bb06_sol02_headonly_apo_1x_s101/"
            "s1_elbow_10_14_bb06_sol02_headonly_apo_1x_s101_data.json"
        ),
        chain_id="A",
        expected_len=92,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_summary.tsv"
        ),
        tsv_key_val="s1_elbow_10_14_bb06_sol02",
        pse_folder_rels=(
            "glyco_binders/results/stage2_6h7h_af3_trimers_2026-12-01",
            "glyco_binders/results/stage2_af3_trimers_2026-12-01",
        ),
        notes="92 aa head+elbow of arm4_trimer_s1_bb06_sol02_mcmc6h (helical bundle chopped off).",
    ),
    ConstructSpec(
        order_index=6,
        construct_id="arm3_single_s2_cp_bb02_sol02",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Matched Monomer)",
        source_cand_id="s2_cp_turn_cap_bb02_sol02",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_af3_out_colab/"
            "fht_stage1a_apo_w4_s02/val_af3/"
            "s2_cp_turn_cap_bb02_sol02_headonly_apo_1x_s101/"
            "s2_cp_turn_cap_bb02_sol02_headonly_apo_1x_s101_data.json"
        ),
        chain_id="A",
        expected_len=89,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_summary.tsv"
        ),
        tsv_key_val="s2_cp_turn_cap_bb02_sol02",
        pse_folder_rels=(
            "glyco_binders/results/stage2_s2_cp_af3_trimers_2026-12-01",
        ),
        notes="89 aa circularly permuted head of arm4_trimer_s2_cp_bb02_sol02_hbnet5h (AF3 JSON verified length = 89 aa).",
    ),
    ConstructSpec(
        order_index=7,
        construct_id="arm3_single_s2_cp_bb11_sol02",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Matched Monomer)",
        source_cand_id="s2_cp_turn_cap_bb11_sol02",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1a_apo_af3_out_colab/"
            "fht_stage1a_apo_w5_s01/val_af3/"
            "s2_cp_turn_cap_bb11_sol02_headonly_apo_1x_s101/"
            "s2_cp_turn_cap_bb11_sol02_headonly_apo_1x_s101_data.json"
        ),
        chain_id="A",
        expected_len=91,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage1b_holo3x_s2_summary.tsv"
        ),
        tsv_key_val="s2_cp_turn_cap_bb11_sol02",
        pse_folder_rels=(
            "glyco_binders/results/stage2_s2_cp_af3_trimers_2026-12-01",
            "glyco_binders/results/fixed_head_rfd4_backbones_2026-12-01",
        ),
        notes="91 aa circularly permuted head of arm4_trimer_s2_cp_bb11_sol02_cctri4h (AF3 JSON verified length = 91 aa). Bare C-term ends in N (...GRRDEN); +GSHHHHHH forms junction NGS (inert in E. coli).",
    ),
    ConstructSpec(
        order_index=8,
        construct_id="arm3_single_mg3v2_29_l1_1_sol01",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Standalone 3-Helix v2)",
        source_cand_id="v2_split_nc_3h_29_l1_1_sol01",
        source_json_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/"
            "stage1b_holo3x_af3_out_colab/mg3v2_w1_stage1b_holo3x_s01/val_af3/"
            "v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101/"
            "v2_split_nc_3h_29_l1_1_sol01_holo_3x_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=118,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        cross_check_json_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1_monomer/af3_out_colab/"
            "mg3v2_pilot_stage1_apo_s03/val_af3/v2_split_nc_3h_29_l1_1_sol01_apo/"
            "v2_split_nc_3h_29_l1_1_sol01_apo_data.json"
        ),
        cross_check_chain_id="A",
        tsv_summary_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/"
            "stage1b_holo3x_summary.tsv"
        ),
        tsv_key_val="v2_split_nc_3h_29_l1_1_sol01",
        pse_folder_rels=(
            "glyco_binders/results/mg3v2_3helix_stage1b_2026-12-01",
        ),
        notes="118 aa 3-helix Mini-Gal3 v2 (gal_iptm=0.707, apo pLDDT 92.75).",
    ),
    ConstructSpec(
        order_index=9,
        construct_id="arm3_single_mg3v2_46_l2_1_sol01",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Standalone 3-Helix v2)",
        source_cand_id="v2_split_nc_3h_46_l2_1_sol01",
        source_json_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/"
            "stage1b_holo3x_af3_out_colab/mg3v2_w1_stage1b_holo3x_s01/val_af3/"
            "v2_split_nc_3h_46_l2_1_sol01_holo_3x_n624_a3g3f_s202/"
            "v2_split_nc_3h_46_l2_1_sol01_holo_3x_n624_a3g3f_s202_data.json"
        ),
        chain_id="B",
        expected_len=123,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        cross_check_json_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1_monomer/af3_out_colab/"
            "mg3v2_pilot_stage1_apo_s04/val_af3/v2_split_nc_3h_46_l2_1_sol01_apo/"
            "v2_split_nc_3h_46_l2_1_sol01_apo_data.json"
        ),
        cross_check_chain_id="A",
        tsv_summary_rel=(
            "glyco_binders/runs/mini_gal3_v2_pilot/stage1b_holo3x/"
            "stage1b_holo3x_summary.tsv"
        ),
        tsv_key_val="v2_split_nc_3h_46_l2_1_sol01",
        pse_folder_rels=(
            "glyco_binders/results/mg3v2_3helix_stage1b_2026-12-01",
        ),
        notes="123 aa 3-helix Mini-Gal3 v2 (gal_iptm=0.717, apo pLDDT 92.08).",
    ),
    ConstructSpec(
        order_index=10,
        construct_id="arm3_single_div_bin2_bb01_sol02",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Diversity 89-104 aa)",
        source_cand_id="bin2_89_104_bb01_sol02",
        source_json_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_af3_out_colab/"
            "mg3_div_s1b_w1_s02/val_af3/"
            "bin2_89_104_bb01_sol02_holo_3x_n624_a3g3f_s202/"
            "bin2_89_104_bb01_sol02_holo_3x_n624_a3g3f_s202_data.json"
        ),
        chain_id="B",
        expected_len=97,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        cross_check_json_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/stage1a_apo_af3_out_colab/"
            "mg3_div_bin2_89_104_apo1x_s01/val_af3/"
            "bin2_89_104_bb01_sol02_apo_monomer/"
            "bin2_89_104_bb01_sol02_apo_monomer_data.json"
        ),
        cross_check_chain_id="A",
        tsv_summary_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_summary.tsv"
        ),
        tsv_key_val="bin2_89_104_bb01_sol02",
        pse_folder_rels=(
            "glyco_binders/results/mg3_div_75_120_stage1b_2026-12-01",
        ),
        notes="97 aa diversity bin2 (89-104 aa) backbone, 2/2 seeds PASS, 5/5 intact, gal_iptm=0.647.",
    ),
    ConstructSpec(
        order_index=11,
        construct_id="arm3_single_div_bin3_bb08_sol01",
        arm="Arm 3",
        arm_label="Single Mini-Gal-3C Monomer",
        priority="Arm 3 (Diversity 105-120 aa)",
        source_cand_id="bin3_105_120_bb08_sol01",
        source_json_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_af3_out_colab/"
            "mg3_div_s1b_w2_s02/val_af3/"
            "bin3_105_120_bb08_sol01_holo_3x_n624_a3g3f_s101/"
            "bin3_105_120_bb08_sol01_holo_3x_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=108,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        cross_check_json_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/stage1a_apo_af3_out_colab/"
            "mg3_div_bin3_105_120_apo1x_s01/val_af3/"
            "bin3_105_120_bb08_sol01_apo_monomer/"
            "bin3_105_120_bb08_sol01_apo_monomer_data.json"
        ),
        cross_check_chain_id="A",
        tsv_summary_rel=(
            "glyco_binders/runs/mini_gal3_div_75_120/stage1b_holo3x_summary.tsv"
        ),
        tsv_key_val="bin3_105_120_bb08_sol01",
        pse_folder_rels=(
            "glyco_binders/results/mg3_div_75_120_stage1b_2026-12-01",
        ),
        notes="108 aa diversity bin3 (105-120 aa) backbone, 4/5 intact, gal_iptm=0.700.",
    ),
    # --- Arm 4: PRIORITY #1 Trimer Mini-Gal-3C Winners ---
    ConstructSpec(
        order_index=12,
        construct_id="arm4_trimer_104_m01_h7_cctri",
        arm="Arm 4",
        arm_label="PRIORITY #1 — Trimer Mini-Gal-3C Winner",
        priority="PRIORITY #1",
        source_cand_id="w16b_wt_16a_104_m01_h7_cctri",
        source_json_rel=(
            "glyco_binders/runs/wave16b_wt_n174_homotrimer/af3_out_colab/"
            "w16b_wt_n174_104_m01_h7/val_af3/"
            "w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101/"
            "w16b_wt_16a_104_m01_h7_cctri_pos_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=117,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        matched_parent_id="arm3_single_104_m01",
        matched_position="prefix",
        tsv_summary_rel=(
            "glyco_binders/runs/wave16b_wt_n174_homotrimer/"
            "wave16b_wt_n174_summary.tsv"
        ),
        tsv_key_val="w16b_wt_16a_104_m01_h7_cctri",
        md_summary_rel=(
            "glyco_binders/results/md_completed_50ns_2026-12-01/"
            "pos_n624_a3g3f_50ns_detailed_audit.json"
        ),
        pse_folder_rels=(
            "glyco_binders/results/md_completed_50ns_2026-12-01",
            "glyco_binders/results/md_completed_2026-12-02",
            "glyco_binders/results/md_running_structures_2026-12-01",
        ),
        notes="50 ns MD PROVEN: 97.69% (0-50 ns) / 100.0% (40-50 ns) simultaneous 3/3 Gal, stalk COM 50 ns final 10.96 A / 0-50 ns mean 11.40 A, stalk RMSD 50 ns final 1.15 A / 0-50 ns mean 1.26 A, 0 clashes.",
    ),
    ConstructSpec(
        order_index=13,
        construct_id="arm4_trimer_s1_bb08_sol01_cctri7h",
        arm="Arm 4",
        arm_label="PRIORITY #1 — Trimer Mini-Gal-3C Winner",
        priority="PRIORITY #1",
        source_cand_id="s1_elbow_10_14_bb08_sol01_cctri7h",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_6h7h_af3_out_colab/"
            "fht_s1_6h7h_holo_s01/val_af3/"
            "s1_elbow_10_14_bb08_sol01_cctri7h_pos_n624_a3g3f_s101/"
            "s1_elbow_10_14_bb08_sol01_cctri7h_pos_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=147,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        matched_parent_id="arm3_single_s1_bb08_sol01",
        matched_position="prefix",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_6h7h_summary.tsv"
        ),
        tsv_key_val="s1_elbow_10_14_bb08_sol01_cctri7h",
        md_summary_rel=(
            "glyco_binders/results/md_completed_2026-12-02/"
            "bb08_sol01_cctri7h_40ns_audit.json"
        ),
        pse_folder_rels=(
            "glyco_binders/results/md_completed_2026-12-02",
            "glyco_binders/results/stage2_6h7h_af3_trimers_2026-12-01",
            "glyco_binders/results/stage2_af3_trimers_2026-12-01",
        ),
        notes="PI F4-marked S1 #1; 40 ns MD PROVEN (751 frames): 99.60% Trp <=5.0 A (98.27% <=4.5 A, 100.0% pocket <5.0 A), mean stalk COM 11.22 A (40 ns final 11.36 A), stalk self-RMSD mean 1.08 A, early_stop_was_false_positive_full_chain=true, 0.006 A AF3 splay, 0 clashes.",
    ),
    ConstructSpec(
        order_index=14,
        construct_id="arm4_trimer_s1_bb06_sol02_mcmc6h",
        arm="Arm 4",
        arm_label="PRIORITY #1 — Trimer Mini-Gal-3C Winner",
        priority="PRIORITY #1",
        source_cand_id="s1_elbow_10_14_bb06_sol02_mcmc6h",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_6h7h_af3_out_colab/"
            "fht_s1_6h7h_holo_s01/val_af3/"
            "s1_elbow_10_14_bb06_sol02_mcmc6h_pos_n624_a3g3f_s101/"
            "s1_elbow_10_14_bb06_sol02_mcmc6h_pos_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=139,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        matched_parent_id="arm3_single_s1_bb06_sol02",
        matched_position="prefix",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s1_6h7h_summary.tsv"
        ),
        tsv_key_val="s1_elbow_10_14_bb06_sol02_mcmc6h",
        pse_folder_rels=(
            "glyco_binders/results/stage2_6h7h_af3_trimers_2026-12-01",
            "glyco_binders/results/stage2_af3_trimers_2026-12-01",
        ),
        notes="PI F4-marked S1 #2; 7/10 intact, 3/3 Gal, 0 clashes, 0.015 A splay, 8.92 A stalk COM max.",
    ),
    ConstructSpec(
        order_index=15,
        construct_id="arm4_trimer_s2_cp_bb02_sol02_hbnet5h",
        arm="Arm 4",
        arm_label="PRIORITY #1 — Trimer Mini-Gal-3C Winner",
        priority="PRIORITY #1",
        source_cand_id="s2_cp_turn_cap_bb02_sol02_hbnet5h",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_af3_out_colab/"
            "fht_s2_stage2_holo_w1_s01/val_af3/"
            "s2_cp_turn_cap_bb02_sol02_hbnet5h_pos_n624_a3g3f_s101/"
            "s2_cp_turn_cap_bb02_sol02_hbnet5h_pos_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=129,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        matched_parent_id="arm3_single_s2_cp_bb02_sol02",
        matched_position="prefix",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_summary.tsv"
        ),
        tsv_key_val="s2_cp_turn_cap_bb02_sol02_hbnet5h",
        pse_folder_rels=(
            "glyco_binders/results/stage2_s2_cp_af3_trimers_2026-12-01",
        ),
        notes="S2 Circular Permutation #1 (AF3 JSON verified length = 129 aa); 7/10 intact, 3/3 Gal, 0 clashes, 0.004 A splay, 9.96 A COM, gal_iptm=0.583, LIVE on G4 MD.",
    ),
    ConstructSpec(
        order_index=16,
        construct_id="arm4_trimer_s2_cp_bb11_sol02_cctri4h",
        arm="Arm 4",
        arm_label="PRIORITY #1 — Trimer Mini-Gal-3C Winner",
        priority="PRIORITY #1",
        source_cand_id="s2_cp_turn_cap_bb11_sol02_cctri4h",
        source_json_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_af3_out_colab/"
            "fht_s2_stage2_holo_w1_s03/val_af3/"
            "s2_cp_turn_cap_bb11_sol02_cctri4h_pos_n624_a3g3f_s101/"
            "s2_cp_turn_cap_bb11_sol02_cctri4h_pos_n624_a3g3f_s101_data.json"
        ),
        chain_id="B",
        expected_len=121,
        free_terminus="C-term",
        tag_scheme="C-term GSHHHHHH",
        matched_parent_id="arm3_single_s2_cp_bb11_sol02",
        matched_position="prefix",
        tsv_summary_rel=(
            "glyco_binders/runs/fixed_head_trimer_rfd4/stage2_s2_cp_summary.tsv"
        ),
        tsv_key_val="s2_cp_turn_cap_bb11_sol02_cctri4h",
        pse_folder_rels=(
            "glyco_binders/results/stage2_s2_cp_af3_trimers_2026-12-01",
            "glyco_binders/results/fixed_head_rfd4_backbones_2026-12-01",
        ),
        notes="S2 Circular Permutation #2 (AF3 JSON verified length = 121 aa); 9/10 intact, 3/3 Gal, 0 clashes, 0.082 A splay, 10.57 A COM.",
    ),
)


def extract_chain_sequence_from_af3_json(json_path: Path, chain_id: str) -> str:
    """Extract a protein chain sequence verbatim from an AF3 input or _data.json."""
    if not json_path.is_file():
        raise FileNotFoundError(f"Missing AF3 JSON: {json_path}")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    for entry in data.get("sequences", []):
        prot = entry.get("protein")
        if not prot:
            continue
        pid = prot.get("id")
        if pid == chain_id or (isinstance(pid, list) and chain_id in pid):
            seq = prot.get("sequence", "")
            if not seq or not re.fullmatch(r"[A-Z]+", seq):
                raise ValueError(f"Invalid protein sequence in {json_path} chain {chain_id}")
            return seq
    raise KeyError(f"Chain {chain_id!r} not found in {json_path}")


def longest_common_substring(a: str, b: str) -> str:
    """Return longest contiguous common substring between two sequences."""
    best = ""
    la, lb = len(a), len(b)
    dp = [0] * (lb + 1)
    for i in range(1, la + 1):
        new_dp = [0] * (lb + 1)
        ai = a[i - 1]
        for j in range(1, lb + 1):
            if ai == b[j - 1]:
                val = dp[j - 1] + 1
                new_dp[j] = val
                if val > len(best):
                    best = a[i - val : i]
        dp = new_dp
    return best


def compute_denovo_proline_count(seq: str, wt_gal3c_seq: str) -> tuple[int, int]:
    """Return (n_pro_total, n_denovo_pro) masking out conserved WT Gal-3C segments."""
    n_pro_total = seq.count("P")
    if n_pro_total == 0:
        return 0, 0
    if wt_gal3c_seq in seq:
        idx = seq.index(wt_gal3c_seq)
        non_wt = seq[:idx] + seq[idx + len(wt_gal3c_seq) :]
        return n_pro_total, non_wt.count("P")
    lcs = longest_common_substring(wt_gal3c_seq, seq)
    if len(lcs) < 20:
        raise ValueError(
            f"Expected conserved WT Gal-3C core (>=20 aa) in sequence, got LCS={len(lcs)}"
        )
    idx = seq.index(lcs)
    non_wt = seq[:idx] + seq[idx + len(lcs) :]
    return n_pro_total, non_wt.count("P")


def find_sequons(seq: str) -> list[str]:
    """Return all N[^P][ST] sequon matches (overlapping aware)."""
    return [m.group(1) for m in SEQUON_RE.finditer(seq)]


def estimate_mw_kda(seq: str) -> float:
    """Compute average molecular weight in kDa."""
    mass = 18.01528 + sum(AA_WEIGHTS[aa] for aa in seq)
    return round(mass / 1000.0, 2)


def read_tsv_row(tsv_path: Path, key_col: str, key_val: str) -> dict[str, str]:
    """Read matching row from TSV summary if available."""
    if not tsv_path.is_file():
        return {}
    with tsv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if row.get(key_col) == key_val:
                return row
    return {}


def format_metrics_summary(
    spec: ConstructSpec, tsv_row: dict[str, str], md_data: dict[str, Any] | None
) -> tuple[str, str]:
    """Return (af3_metrics_summary, md_status_summary) from disk records."""
    af3_parts: list[str] = []
    if spec.construct_id == "arm1_wt_gal3c_monomer":
        if tsv_row:
            af3_parts.append(
                f"apo pTM={tsv_row.get('apo_ptm', 'NA')}, pLDDT={tsv_row.get('apo_plddt', 'NA')}, "
                f"motif_RMSD={tsv_row.get('motif_ca_rmsd', 'NA')} A"
            )
    elif spec.construct_id == "arm2_wt_gal3c_s1_rib_bb07_sol02":
        if tsv_row:
            gal_ip = float(tsv_row.get("holo_gal_iptm", "0") or 0)
            af3_parts.append(
                f"{tsv_row.get('holo_n_intact')}/{tsv_row.get('holo_n_samples')} intact, "
                f"{tsv_row.get('holo_n_gal')}/3 Gal, gal_ipTM={gal_ip:.3f}, "
                f"splay={tsv_row.get('holo_tip_splay_A')} A, clashes={tsv_row.get('holo_bare_clash')}"
            )
    elif spec.arm == "Arm 3":
        if tsv_row:
            if "apo_ptm" in tsv_row:
                af3_parts.append(
                    f"apo pTM={tsv_row['apo_ptm']}, pLDDT={tsv_row.get('apo_plddt', 'NA')}"
                )
            elif "ptm" in tsv_row:
                af3_parts.append(
                    f"apo pTM={tsv_row['ptm']}, pLDDT={tsv_row.get('pLDDT_mean', 'NA')}, "
                    f"core_RMSD={tsv_row.get('core_104_ca_rmsd_A', 'NA')} A"
                )
            if "gal_iptm_mean" in tsv_row:
                gal_ip = float(tsv_row["gal_iptm_mean"])
                af3_parts.append(
                    f"holo_3x {tsv_row.get('n_intact')}/{tsv_row.get('n_samples_inspected')} intact, "
                    f"{tsv_row.get('n_gal_engaged')}/3 Gal, gal_ipTM={gal_ip:.3f}, "
                    f"clashes={tsv_row.get('full_bare_clash_3A')}"
                )
    elif spec.arm == "Arm 4":
        if spec.construct_id == "arm4_trimer_104_m01_h7_cctri" and tsv_row:
            af3_parts.append(
                f"{tsv_row.get('n_intact_samples_pos')}/10 intact, "
                f"{tsv_row.get('pos_n_gals_engaged_c45')}/3 Gal, "
                f"gal_ipTM={float(tsv_row.get('pos_gal_iptm_mean', '0')):.3f}, "
                f"clashes={tsv_row.get('pos_full_bare_clash_3A')}"
            )
        elif tsv_row:
            gal_ip = float(tsv_row.get("holo_gal_iptm", "0") or 0)
            af3_parts.append(
                f"{tsv_row.get('holo_n_intact')}/{tsv_row.get('holo_n_samples')} intact, "
                f"{tsv_row.get('holo_n_gal')}/3 Gal, gal_ipTM={gal_ip:.3f}, "
                f"splay={tsv_row.get('holo_tip_splay_A')} A, "
                f"COM_max={tsv_row.get('holo_stalk_com_dist_max_A')} A, "
                f"clashes={tsv_row.get('holo_bare_clash')}"
            )

    md_summary = "N/A (monomer/control)"
    if spec.construct_id == "arm4_trimer_104_m01_h7_cctri" and md_data:
        w0 = md_data["window_0_50ns"]
        w40 = md_data["window_40_50ns"]
        f50 = md_data["snapshots"]["frame_50ns_final"]
        md_summary = (
            f"50 ns MD PROVEN: 3/3 Gal {w0['all_3_gal_bound_pct_lt5A']:.1f}% (0-50 ns) / "
            f"{w40['all_3_gal_bound_pct_lt5A']:.1f}% (40-50 ns), "
            f"stalk COM 50 ns final {f50['com25_max_A']:.2f} A / 0-50 ns mean {w0['stalk_25res_com_max_mean_A']:.2f} A, "
            f"stalk RMSD 50 ns final {f50['stalk_self_rmsd_A']:.2f} A / 0-50 ns mean {w0['stalk_self_rmsd_mean_A']:.2f} A"
        )
    elif spec.construct_id == "arm4_trimer_s1_bb08_sol01_cctri7h" and md_data:
        n_frames = md_data["n_frames_traj_pdb"]
        ns_el = md_data["ns_elapsed"]
        gal = md_data["gal_occupancy_0_40ns"]
        stalk = md_data["stalk_0_40ns"]
        f40 = md_data["snapshots"]["frame_40ns_final"]
        fp_flag = str(md_data["early_stop_was_false_positive_full_chain"]).lower()
        md_summary = (
            f"{ns_el:.0f} ns MD PROVEN ({n_frames} frames): 3/3 Gal "
            f"{gal['all_3_gal_trp_le_5_0A_all_frames_pct']:.2f}% Trp <=5.0 A "
            f"({gal['all_3_gal_trp_le_4_5A_all_frames_pct']:.2f}% <=4.5 A, "
            f"{gal['all_3_gal_pocket_lt_5_0A_all_frames_pct']:.1f}% pocket <5.0 A), "
            f"mean stalk COM {stalk['cterm_25res_com_max_mean_A']:.2f} A "
            f"(40 ns final {f40['cterm_25res_com_max_A']:.2f} A), "
            f"stalk self-RMSD mean {stalk['stalk_self_rmsd_mean_A']:.2f} A, "
            f"early_stop_was_false_positive_full_chain={fp_flag}"
        )
    elif spec.construct_id == "arm4_trimer_s2_cp_bb02_sol02_hbnet5h":
        md_summary = "LIVE on G4 100 ns MD"
    elif spec.arm == "Arm 4":
        md_summary = "AF3-validated trimer lead"

    return "; ".join(af3_parts) if af3_parts else "AF3-verified", md_summary


def build_panel(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    """Extract, verify, and write the 4-arm wet-lab ordering package."""
    wt_gal3c_seq = extract_chain_sequence_from_af3_json(
        repo_root / WT_GAL3C_REF_JSON_REL, "A"
    )

    records: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for spec in CONSTRUCT_SPECS:
        json_path = repo_root / spec.source_json_rel
        seq = extract_chain_sequence_from_af3_json(json_path, spec.chain_id)

        if len(seq) != spec.expected_len:
            raise ValueError(
                f"{spec.construct_id}: expected len {spec.expected_len}, got {len(seq)} from {json_path}"
            )

        if spec.cross_check_json_rel and spec.cross_check_chain_id:
            cross_seq = extract_chain_sequence_from_af3_json(
                repo_root / spec.cross_check_json_rel, spec.cross_check_chain_id
            )
            if spec.construct_id == "arm1_wt_gal3c_monomer":
                if not cross_seq.startswith(seq):
                    raise ValueError(
                        f"{spec.construct_id}: does not match prefix of {spec.cross_check_json_rel}"
                    )
            elif cross_seq != seq:
                raise ValueError(
                    f"{spec.construct_id}: cross-check sequence mismatch vs {spec.cross_check_json_rel}"
                )

        n_cys = seq.count("C")
        if n_cys != 0:
            raise ValueError(f"{spec.construct_id}: n_cys={n_cys} != 0")

        n_pro_total, n_denovo_pro = compute_denovo_proline_count(seq, wt_gal3c_seq)
        if n_denovo_pro != 0:
            raise ValueError(f"{spec.construct_id}: n_denovo_pro={n_denovo_pro} != 0")

        bare_sequons = find_sequons(seq)
        if bare_sequons:
            raise ValueError(
                f"{spec.construct_id}: bare n_sequons={len(bare_sequons)} ({bare_sequons})"
            )

        if spec.free_terminus == "C-term":
            his6_id: str | None = f"{spec.construct_id}_His6"
            his6_seq: str | None = seq + HIS6_CTERM_TAG
        elif spec.free_terminus == "N-term":
            his6_id = f"{spec.construct_id}_N_His6"
            his6_seq = HIS6_NTERM_TAG + seq
        else:
            raise ValueError(
                f"{spec.construct_id}: unsupported free_terminus={spec.free_terminus!r}"
            )
        if his6_seq.count("C") != 0:
            raise ValueError(f"{his6_id}: n_cys != 0")
        _, his6_denovo_pro = compute_denovo_proline_count(his6_seq, wt_gal3c_seq)
        if his6_denovo_pro != 0:
            raise ValueError(f"{his6_id}: n_denovo_pro != 0")
        his6_sequons = find_sequons(his6_seq)
        if spec.free_terminus == "N-term" and his6_sequons:
            raise ValueError(f"{his6_id}: unexpected sequons {his6_sequons}")

        tsv_row: dict[str, str] = {}
        if spec.tsv_summary_rel and spec.tsv_key_val:
            tsv_path = repo_root / spec.tsv_summary_rel
            tsv_row = read_tsv_row(tsv_path, spec.tsv_key_col, spec.tsv_key_val)
            tsv_seq = tsv_row.get("sequence", "").strip()
            if tsv_seq and tsv_seq != seq:
                raise ValueError(
                    f"{spec.construct_id}: TSV sequence mismatch vs AF3 JSON {json_path}"
                )

        md_data: dict[str, Any] | None = None
        if spec.md_summary_rel:
            md_path = repo_root / spec.md_summary_rel
            if md_path.is_file():
                md_data = json.loads(md_path.read_text(encoding="utf-8"))

        af3_metrics, md_metrics = format_metrics_summary(spec, tsv_row, md_data)

        pse_folders = [str((repo_root / rel).resolve()) for rel in spec.pse_folder_rels]

        rec = {
            "order_index": spec.order_index,
            "construct_id": spec.construct_id,
            "arm": spec.arm,
            "arm_label": spec.arm_label,
            "priority": spec.priority,
            "source_cand_id": spec.source_cand_id,
            "seq_len_aa": len(seq),
            "ordered_len_aa": len(his6_seq) if his6_seq else len(seq),
            "mw_bare_kda": estimate_mw_kda(seq),
            "mw_ordered_kda": estimate_mw_kda(his6_seq) if his6_seq else estimate_mw_kda(seq),
            "free_terminus": spec.free_terminus,
            "tag_scheme": spec.tag_scheme,
            "n_cys": n_cys,
            "n_pro_native_gal3c": n_pro_total,
            "n_denovo_pro": n_denovo_pro,
            "n_sequons_bare": len(bare_sequons),
            "his6_junction_sequons": ";".join(his6_sequons) if his6_sequons else "0",
            "matched_parent_id": spec.matched_parent_id or "",
            "matched_position": spec.matched_position or "",
            "monomer_trimer_match": "N/A",
            "af3_metrics": af3_metrics,
            "md_status": md_metrics,
            "source_json": str(json_path),
            "pse_folders": "; ".join(pse_folders),
            "sequence_bare": seq,
            "his6_construct_id": his6_id or "",
            "sequence_his6": his6_seq or "",
            "notes": spec.notes,
        }
        records.append(rec)
        by_id[spec.construct_id] = rec

    # Verify exact monomer-vs-trimer sequence matching in both directions.
    for spec in CONSTRUCT_SPECS:
        if not spec.matched_parent_id:
            continue
        parent = by_id[spec.matched_parent_id]
        child = by_id[spec.construct_id]
        p_seq = parent["sequence_bare"]
        c_seq = child["sequence_bare"]
        if spec.matched_position == "prefix":
            ok = c_seq.startswith(p_seq)
        elif spec.matched_position == "suffix":
            ok = c_seq.endswith(p_seq)
        else:
            raise ValueError(f"Unknown matched_position: {spec.matched_position}")
        if not ok:
            raise ValueError(
                f"Monomer-vs-trimer sequence mismatch: {parent['construct_id']} "
                f"is not an exact {spec.matched_position} of {child['construct_id']}"
            )
        parent["monomer_trimer_match"] = (
            f"EXACT_{spec.matched_position.upper()}_OF:{child['construct_id']}"
        )
        child["monomer_trimer_match"] = (
            f"CONTAINS_EXACT_{spec.matched_position.upper()}:{parent['construct_id']}"
        )
        parent["matched_parent_id"] = child["construct_id"]
        parent["matched_position"] = f"child_of_{spec.matched_position}"

    out_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = out_dir / "wetlab_testable_panel_2026-12-02.tsv"
    fasta_path = out_dir / "wetlab_testable_panel_2026-12-02.fasta"
    md_path = out_dir / "WETLAB_ORDERING_SUMMARY_2026-12-02.md"

    tsv_fields = [
        "order_index",
        "construct_id",
        "arm",
        "arm_label",
        "priority",
        "source_cand_id",
        "seq_len_aa",
        "ordered_len_aa",
        "mw_bare_kda",
        "mw_ordered_kda",
        "free_terminus",
        "tag_scheme",
        "n_cys",
        "n_pro_native_gal3c",
        "n_denovo_pro",
        "n_sequons_bare",
        "his6_junction_sequons",
        "matched_parent_id",
        "monomer_trimer_match",
        "af3_metrics",
        "md_status",
        "source_json",
        "pse_folders",
        "sequence_bare",
        "his6_construct_id",
        "sequence_his6",
        "notes",
    ]
    with tsv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=tsv_fields, delimiter="\t")
        writer.writeheader()
        for rec in records:
            writer.writerow({k: rec[k] for k in tsv_fields})

    fasta_lines: list[str] = []
    for rec in records:
        fasta_lines.append(
            f">{rec['construct_id']} | {rec['arm']} | len={rec['seq_len_aa']}aa | "
            f"free_term={rec['free_terminus']} | tag={rec['tag_scheme']} | "
            f"cys={rec['n_cys']} | denovo_pro={rec['n_denovo_pro']} | sequons={rec['n_sequons_bare']}"
        )
        fasta_lines.append(rec["sequence_bare"])
        if rec["sequence_his6"]:
            tag_label = (
                "N-term_MHHHHHHGS"
                if rec["free_terminus"] == "N-term"
                else "C-term_GSHHHHHH"
            )
            fasta_lines.append(
                f">{rec['his6_construct_id']} | {rec['arm']} | len={rec['ordered_len_aa']}aa | "
                f"tag={tag_label} | cys={rec['n_cys']} | denovo_pro={rec['n_denovo_pro']} | "
                f"his6_junction_sequons={rec['his6_junction_sequons']}"
            )
            fasta_lines.append(rec["sequence_his6"])
    fasta_path.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")

    # Plain-English Markdown summary with clickable work folder links.
    all_pse_folders: list[Path] = []
    seen_folders: set[Path] = set()
    for spec in CONSTRUCT_SPECS:
        for rel in spec.pse_folder_rels:
            p = (repo_root / rel).resolve()
            if p not in seen_folders:
                seen_folders.add(p)
                all_pse_folders.append(p)

    md_lines = [
        "# 4-Arm Wet-Lab Testable Ordering Package (2026-12-02)",
        "",
        "Prepared for *E. coli* cytoplasmic expression (`0` cysteines, `0` de novo prolines, `0` internal N-glycosylation sequons in every construct; all sequences extracted verbatim from verified AlphaFold 3 / MD JSONs on disk).",
        "",
        "## How the 4 Arms Work Together",
        "",
        "- **Arm 1 — Positive Control (`1` construct):** Single native human Gal-3C (`C173S`, `138 aa`) with C-terminal `GSHHHHHH` tag. Confirms baseline monomeric galactose binding.",
        "- **Arm 2 — Multivalent Proof-of-Concept (`1` construct):** Trimer of native human Gal-3C (`215 aa` bare / `224 aa` ordered). **Important cloning & expression note:** its free terminus is the **N-terminus** (the Gal-3C head sits at the C-terminus), so drop N-SUMO and order it with a direct N-terminal **`MHHHHHHGS`** tag (`arm2_wt_gal3c_s1_rib_bb07_sol02_N_His6`, avoiding `MGSSHHHHHH` to prevent `+178 Da` gluconoylation in BL21 and eliminate Ulp1 cleavage / reverse-IMAC; do **not** append a C-terminal His6 tag). For its exposed internal `KKR` / `GGVVDKDK` rib junction, **express in BL21(DE3) at 18 °C and lyse on ice with EDTA-free protease inhibitor cocktail + 1 mM PMSF**.",
        "- **Arm 3 — Single Mini-Gal-3C Monomers (`9` constructs):** Matched monomeric heads (with trimer helical bundles removed) plus standalone 3-helix `Mini-Gal3 v2` and `75-120 aa` diversity monomers, all with C-terminal `GSHHHHHH` tags. These serve as the direct 1x baseline for Arm 4 avidity.",
        "- **Arm 4 — PRIORITY #1 Trimer Mini-Gal-3C Winners (`5` constructs):** Flagship de novo trimeric Mini-Gal-3C candidates with helical coiled-coil stalks pointing away from the sugar (`C-term GSHHHHHH`), including two MD-proven leads (`104_m01_h7_cctri` at `50 ns` and `s1_bb08_sol01_cctri7h` at `40 ns`), PI F4-marked Strategy 1 leads, and Strategy 2 circular-permuted heads.",
        "",
        "## Construct Ordering Table (16 Constructs)",
        "",
        "| # | Arm | Construct ID | Length (Bare / Ordered) | Tagging | Hygiene (Cys / De Novo Pro / Bare Sequon) | Key Validation | `.pse` Folder |",
        "|---:|---|---|---:|---|---|---|---|",
    ]
    for rec in records:
        len_str = (
            f"{rec['seq_len_aa']} / {rec['ordered_len_aa']} aa"
            if rec["sequence_his6"]
            else f"{rec['seq_len_aa']} aa"
        )
        hygiene = f"{rec['n_cys']} / {rec['n_denovo_pro']} / {rec['n_sequons_bare']}"
        if rec["his6_junction_sequons"] != "0":
            hygiene += f" (His6 jxn: {rec['his6_junction_sequons']})"
        if rec["md_status"].startswith(("50 ns", "40 ns", "LIVE")):
            val_str = f"{rec['af3_metrics']}; {rec['md_status']}"
        else:
            val_str = rec["af3_metrics"]
        first_pse = (
            Path(rec["pse_folders"].split("; ")[0]) if rec["pse_folders"] else out_dir
        )
        pse_link = f"[{first_pse.name}](file://{first_pse})"
        md_lines.append(
            f"| {rec['order_index']} | {rec['arm']} | `{rec['construct_id']}` | {len_str} | "
            f"{rec['tag_scheme']} | {hygiene} | {val_str} | {pse_link} |"
        )

    md_lines.extend(
        [
            "",
            "## Clickable `work` `.pse` Structure Folders",
            "",
        ]
    )
    for folder in all_pse_folders:
        n_pse = len(list(folder.glob("*.pse"))) if folder.is_dir() else 0
        md_lines.append(f"- [{folder.name}](file://{folder}) (`{n_pse}` `.pse` files)")

    md_lines.extend(
        [
            "",
            "## Practical Wet-Lab & Sequence Notes",
            "",
            "1. **Verified AF3 Lengths for Strategy 2 Circular Permutants:** Extracting directly from the verified AF3 JSONs on disk confirms `arm3_single_s2_cp_bb02_sol02` is `89 aa` (`129 aa` trimer with `hbnet5h`) and `arm3_single_s2_cp_bb11_sol02` is `91 aa` (`121 aa` trimer with `cctri4h`).",
            "2. **Arm 2 Tag Orientation & Protease Defense:** `arm2_wt_gal3c_s1_rib_bb07_sol02` places the `hbnet5h + rib_bb07` trimerization stalk at the N-terminus and native `Gal-3C` at the C-terminus, so we drop N-SUMO and emit `arm2_wt_gal3c_s1_rib_bb07_sol02_N_His6` = **`MHHHHHHGS` + bare ORF** (`224 aa`, `0 Cys`, `0` new sequons; avoids `MGSSHHHHHH` `+178 Da` gluconoylation in BL21 and eliminates Ulp1 cleavage / reverse-IMAC). For the exposed internal `KKR` / `GGVVDKDK` rib junction, **express in BL21(DE3) at 18 °C and lyse on ice with EDTA-free protease inhibitor cocktail + 1 mM PMSF**.",
            "3. **C-terminal Junction Note (`arm3_single_s2_cp_bb11_sol02_His6`):** The bare sequence ends with `...GRRDEN` (`0` sequons). Appending `GSHHHHHH` forms `NGS` at the C-terminal tag junction; this is inert in *E. coli* cytoplasmic expression (no N-glycosylation machinery), or can be avoided by using `GSGHHHHHH` if ever moved to mammalian cells.",
            "4. **Package Files:**",
            f"   - TSV table: [wetlab_testable_panel_2026-12-02.tsv](file://{tsv_path.resolve()})",
            f"   - FASTA file: [wetlab_testable_panel_2026-12-02.fasta](file://{fasta_path.resolve()})",
            "",
        ]
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "n_constructs": len(records),
        "tsv_path": str(tsv_path),
        "fasta_path": str(fasta_path),
        "md_path": str(md_path),
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build 4-arm wet-lab ordering package.")
    default_root = Path(__file__).resolve().parent.parent
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "results" / "wetlab_testable_panel_2026-12-02",
    )
    args = parser.parse_args(argv)
    summary = build_panel(args.repo_root.resolve(), args.out_dir.resolve())
    print(
        f"BUILT_WETLAB_PANEL n={summary['n_constructs']} "
        f"tsv={summary['tsv_path']} fasta={summary['fasta_path']} md={summary['md_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
