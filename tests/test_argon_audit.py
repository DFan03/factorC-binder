"""Unit tests for Argon's automated multi-gate CLI auditor and specialist CLI validators.

Compatible with both `python3 -m unittest discover -s tests -p "test_*_audit.py" -v`
(pure stdlib inside restricted sandboxes) and `pytest -q`.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ARGON_CLI = REPO_ROOT / "agents" / "argon-reviewer" / "tools" / "argon_audit.py"
HELIUM_CLI = REPO_ROOT / "agents" / "helium-html" / "tools" / "validate_html.py"
PLATINUM_CLI = REPO_ROOT / "agents" / "platinum-director" / "tools" / "check_sci_spec.py"
SILICON_CLI = REPO_ROOT / "agents" / "silicon-scout" / "tools" / "check_dossier.py"


def _load_argon_module():
    spec = importlib.util.spec_from_file_location("argon_audit", ARGON_CLI)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["argon_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


argon = _load_argon_module()


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ARGON_CLI), *cli_args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class TestArgonAudit(unittest.TestCase):
    """Test suite for argon_audit.py and companion specialist CLI validators."""

    def test_real_repo_html_and_handover_tsvs_pass(self) -> None:
        """Clean repository HTML dashboards and N624 handover/winner TSVs must pass with exit 0."""
        workflow_html = REPO_ROOT / "docs" / "proposed_agent_workflow.html"
        comparison_html = REPO_ROOT / "docs" / "N624_v1_to_v4_comparison.html"
        b02_metrics_tsv = (
            REPO_ROOT / "ready_to_test" / "N624-B02_2026-11-24" / "N624-B02_2026-11-24_metrics.tsv"
        )
        picks_tsv = REPO_ROOT / "results" / "N624_big" / "picks" / "picks.tsv"

        res = _run_cli(
            "--check-html",
            str(workflow_html),
            str(comparison_html),
            "--check-metrics",
            str(b02_metrics_tsv),
            "--check-sequences",
            str(picks_tsv),
            "--check-privacy",
            str(b02_metrics_tsv),
            "--json",
        )
        self.assertEqual(res.returncode, 0, f"Unexpected audit failure:\n{res.stdout}\n{res.stderr}")
        payload = json.loads(res.stdout)
        self.assertEqual(payload["verdict"], "ACCEPTED")
        self.assertEqual(payload["issue_count"], 0)
        self.assertEqual(payload["checked_files"], 5)

    def test_v4_designs_pass_strict_forbid_sequon(self) -> None:
        """SolubleMPNN v4 designs_v4.tsv must pass 0 Cys, 0 Pro, and --forbid-sequon."""
        designs_v4 = REPO_ROOT / "results" / "N624_v4_big" / "designs_v4.tsv"
        res = _run_cli(
            "--check-sequences",
            str(designs_v4),
            "--name-col",
            "design_id",
            "--forbid-sequon",
        )
        self.assertEqual(res.returncode, 0, res.stdout)

    def test_catches_injected_cdn_links_and_unbalanced_html(self) -> None:
        """HTML checker must flag external http(s):// src/href/@import links and unclosed DOM tags."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = pathlib.Path(td)
            bad_html = tmp_path / "bad_dashboard.html"
            bad_html.write_text(
                "<!DOCTYPE html>\n"
                "<html><head>\n"
                '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter">\n'
                '<script src="http://cdn.jsdelivr.net/npm/chart.js"></script>\n'
                "<style>@import url('https://example.com/theme.css');</style>\n"
                "</head><body><div><span>unclosed span</div></body></html>\n",
                encoding="utf-8",
            )
            res = _run_cli("--check-html", str(bad_html), "--json")
            self.assertEqual(res.returncode, 1)
            payload = json.loads(res.stdout)
            self.assertEqual(payload["verdict"], "NEEDS_FIX")
            rules = {item["rule"] for item in payload["issues"]}
            self.assertIn("HTML_EXTERNAL_CDN", rules)
            self.assertIn("HTML_UNBALANCED_TAG", rules)
            cdn_hits = [i for i in payload["issues"] if i["rule"] == "HTML_EXTERNAL_CDN"]
            self.assertEqual(len(cdn_hits), 3)

    def test_catches_cys_pro_and_sequon_while_honoring_rfd4_exemption(self) -> None:
        """Sequence gate blocks Cys everywhere, Pro on MPNN rows, and handles RFD4-* exemptions."""
        with tempfile.TemporaryDirectory() as td:
            tmp_path = pathlib.Path(td)
            seq_tsv = tmp_path / "candidates.tsv"
            seq_tsv.write_text(
                "name\tsequence\n"
                "BB99-A\tSAEELKKLLEELKKL\n"
                "RFD4-99A\tSAEELPKLLEELNKT\n",
                encoding="utf-8",
            )
            res_ok = _run_cli("--check-sequences", str(seq_tsv))
            self.assertEqual(res_ok.returncode, 0, res_ok.stdout)

            res_seq_fail = _run_cli("--check-sequences", str(seq_tsv), "--forbid-sequon")
            self.assertEqual(res_seq_fail.returncode, 1)
            self.assertIn("SEQUON_VIOLATION", res_seq_fail.stdout)

            res_seq_exempt = _run_cli(
                "--check-sequences", str(seq_tsv), "--forbid-sequon", "--exempt-rfd4-sequon"
            )
            self.assertEqual(res_seq_exempt.returncode, 0, res_seq_exempt.stdout)

            bad_tsv = tmp_path / "bad_candidates.tsv"
            bad_tsv.write_text(
                "name\tsequence\n"
                "BB99-B\tSAEELPKLLEELKKL\n"
                "RFD4-99B\tSAEELCKLLEELKKL\n",
                encoding="utf-8",
            )
            res_bad = _run_cli("--check-sequences", str(bad_tsv), "--json")
            self.assertEqual(res_bad.returncode, 1)
            payload = json.loads(res_bad.stdout)
            rules = {item["rule"] for item in payload["issues"]}
            self.assertIn("PRO_VIOLATION", rules)
            self.assertIn("CYS_VIOLATION", rules)

    def test_catches_ipv4_tmp_and_ms_leaks_without_false_positives(self) -> None:
        """Privacy gate catches real IPv4s, scripts/design /tmp misuse, and MS_STANDARD leaks."""
        fake_ip = ".".join(("10", "24", "88", "19"))
        with tempfile.TemporaryDirectory() as td:
            tmp_path = pathlib.Path(td)
            clean_doc = tmp_path / "clean_notes.md"
            clean_doc.write_text(
                "Local loopback 127.0.0.1 and 0.0.0.0 are safe, as is version v1.2.3.4 or cuda-12.4.1.0.\n"
                "Server temp stays in <DATA_ROOT>/tmp via ssh work.\n",
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("--check-privacy", str(clean_doc)).returncode, 0)

            design_dir = tmp_path / "scripts" / "design"
            design_dir.mkdir(parents=True)
            leaky_script = design_dir / "bad_runner.sh"
            leaky_script.write_text(
                "#!/usr/bin/env bash\n"
                f"SERVER_IP={fake_ip}\n"
                "OUT=/tmp/leak_dir\n"
                "REF=MS_STANDARD.md\n",
                encoding="utf-8",
            )
            res = _run_cli("--check-privacy", str(leaky_script), "--json")
            self.assertEqual(res.returncode, 1)
            payload = json.loads(res.stdout)
            rules = {item["rule"] for item in payload["issues"]}
            self.assertEqual(rules, {"PRIVACY_IPV4_LEAK", "SERVER_TMP_MISUSE", "PRIVACY_MS_LEAK"})

    def test_meta_governance_files_pass_privacy_while_results_leak_fails(self) -> None:
        """Meta-rule files may name generic MS tokens to forbid them, while results/deliverables fail."""
        res_meta = _run_cli(
            "--check-privacy",
            str(REPO_ROOT / "CLAUDE.md"),
            str(REPO_ROOT / "AGENTS.md"),
            str(REPO_ROOT / "docs" / "agent_playbook.md"),
            str(REPO_ROOT / "agents"),
            str(REPO_ROOT / ".agents"),
            str(REPO_ROOT / "tests"),
            "--json",
        )
        self.assertEqual(res_meta.returncode, 0, f"Meta-rule privacy failure:\n{res_meta.stdout}")
        meta_payload = json.loads(res_meta.stdout)
        self.assertEqual(meta_payload["verdict"], "ACCEPTED")
        self.assertEqual(meta_payload["issue_count"], 0)

        fake_ip = ".".join(("192", "0", "2", "44"))
        with tempfile.TemporaryDirectory() as td:
            tmp_path = pathlib.Path(td)
            results_dir = tmp_path / "results"
            results_dir.mkdir(parents=True)

            ms_leak_doc = results_dir / "leak.md"
            ms_leak_doc.write_text(
                "Summary referencing MS_STANDARD occupancy table in deliverables.\n",
                encoding="utf-8",
            )
            res_ms = _run_cli("--check-privacy", str(ms_leak_doc), "--json")
            self.assertEqual(res_ms.returncode, 1)
            ms_rules = {item["rule"] for item in json.loads(res_ms.stdout)["issues"]}
            self.assertIn("PRIVACY_MS_LEAK", ms_rules)

            ip_leak_doc = results_dir / "leak_ip.md"
            ip_leak_doc.write_text(
                f"Connected directly to host {fake_ip} during run.\n",
                encoding="utf-8",
            )
            res_ip = _run_cli("--check-privacy", str(ip_leak_doc), "--json")
            self.assertEqual(res_ip.returncode, 1)
            ip_rules = {item["rule"] for item in json.loads(res_ip.stdout)["issues"]}
            self.assertIn("PRIVACY_IPV4_LEAK", ip_rules)

            # Even inside agents/**, IPv4 / hostname / key leaks remain strictly blocked
            sim_agent_dir = tmp_path / "agents" / "sample-agent"
            sim_agent_dir.mkdir(parents=True)
            sim_agent_doc = sim_agent_dir / "AGENT.md"
            sim_agent_doc.write_text(
                f"Forbid MS_STANDARD egress, but accidentally leaked {fake_ip}.\n",
                encoding="utf-8",
            )
            res_agent_ip = _run_cli("--check-privacy", str(sim_agent_doc), "--json")
            self.assertEqual(res_agent_ip.returncode, 1)
            agent_rules = {item["rule"] for item in json.loads(res_agent_ip.stdout)["issues"]}
            self.assertEqual(agent_rules, {"PRIVACY_IPV4_LEAK"})

    def test_helium_validate_html_wrapper_delegates_to_argon(self) -> None:
        """Helium's validate_html.py wrapper must validate clean HTML5 blueprints cleanly."""
        workflow_html = REPO_ROOT / "docs" / "proposed_agent_workflow.html"
        res = subprocess.run(
            [sys.executable, str(HELIUM_CLI), str(workflow_html), "--min-bytes", "10000"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"{res.stdout}\n{res.stderr}")

    def test_platinum_check_sci_spec_cli(self) -> None:
        """Platinum's check_sci_spec.py passes complete template and rejects incomplete specs."""
        template_spec = REPO_ROOT / "agents" / "platinum-director" / "templates" / "sci_spec_template.md"
        res_ok = subprocess.run(
            [sys.executable, str(PLATINUM_CLI), str(template_spec)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout)
        self.assertIn("ACCEPTED", res_ok.stdout)

        with tempfile.TemporaryDirectory() as td:
            incomplete_spec = pathlib.Path(td) / "bad_spec.md"
            incomplete_spec.write_text(
                "# Incomplete Spec\n\n## 1. hypothesis\nTest.\n\n## 2. hard_gates\n0 Cys.\n",
                encoding="utf-8",
            )
            res_bad = subprocess.run(
                [sys.executable, str(PLATINUM_CLI), str(incomplete_spec), "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bad.returncode, 1)
            payload = json.loads(res_bad.stdout)
            self.assertEqual(payload["verdict"], "NEEDS_FIX")
            self.assertEqual(payload["issue_count"], 2)

    def test_silicon_check_dossier_cli(self) -> None:
        """Silicon's check_dossier.py validates template + real dossiers and flags missing sections."""
        dossier_template = (
            REPO_ROOT / "agents" / "silicon-scout" / "templates" / "tool_dossier_template.md"
        )
        reglyco_dossier = REPO_ROOT / "docs" / "tool_dossiers" / "reglyco_glycoshape.md"
        rfd4_dossier = REPO_ROOT / "docs" / "tool_dossiers" / "rfd4_proteina.md"

        res_ok = subprocess.run(
            [
                sys.executable,
                str(SILICON_CLI),
                str(dossier_template),
                str(reglyco_dossier),
                str(rfd4_dossier),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_ok.returncode, 0, res_ok.stdout)
        self.assertIn("ACCEPTED", res_ok.stdout)

        with tempfile.TemporaryDirectory() as td:
            bad_dossier = pathlib.Path(td) / "incomplete_tool.md"
            bad_dossier.write_text(
                "# Incomplete Tool Dossier\nLicence: MIT\nNo CLI table, paper workflow, or open questions.\n",
                encoding="utf-8",
            )
            res_bad = subprocess.run(
                [sys.executable, str(SILICON_CLI), str(bad_dossier), "--json"],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bad.returncode, 1)
            payload = json.loads(res_bad.stdout)
            self.assertEqual(payload["verdict"], "NEEDS_FIX")
            self.assertEqual(payload["issue_count"], 3)

    def test_check_round_catches_all_five_failure_modes(self) -> None:
        """Biophysical circuit breaker catches rod collapse, pseudoreplication, dead holo, M2 0/14, and ASSAY_INVALID."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 1. Single-helix rod collapse (rg_norm=4.86, globularity_ok=0 -> ROD_COLLAPSE, exit 2)
            rod_tsv = tmp / "m2_rods.tsv"
            rod_tsv.write_text(
                "design_id\tparent_backbone_id\tsushi4_ipTM\tm2_sushi4_c45\tfusion_ctld_c45\tfull_bare_clash_3A\trg_norm\tglobularity_ok\n"
                "rod_01\tbb1\t0.81\t22\t0\t0\t4.86\t0\n"
                "rod_02\tbb2\t0.79\t20\t0\t0\t3.92\t0\n"
                "bundle_03\tbb3\t0.75\t18\t0\t0\t2.10\t1\n",
                encoding="utf-8",
            )
            r_rod = _run_cli("--check-round", str(rod_tsv), "--json")
            self.assertEqual(r_rod.returncode, 2, r_rod.stdout)
            p_rod = json.loads(r_rod.stdout)
            self.assertEqual(p_rod["verdict"], "ROUND_FAILED")
            rod_rules = {i["rule"] for i in p_rod["issues"]}
            self.assertIn("FOLD_ROD_OR_UNFOLDED", rod_rules)
            self.assertIn("ROD_COLLAPSE", rod_rules)

            # 2. Rossmann 3-of-3 single-backbone pseudoreplication + severe whole-enzyme clash (exit 2)
            pseudo_tsv = tmp / "m1_pseudo.tsv"
            pseudo_tsv.write_text(
                "design_id\tparent_backbone_id\tfold_id\tpos_ipTM\tpocket_overlap\tf_bur_distal\tapo_monomer_ok\tarm2_graft_clash_3A\tfull_bare_clash_3A\n"
                "ross15_a\tbb_ross15\tcath_3_40_50\t0.85\t0.63\t0.60\t1\t27\t413\n"
                "ross15_b\tbb_ross15\tcath_3_40_50\t0.76\t0.62\t0.58\t1\t46\t121\n"
                "ross15_c\tbb_ross15\tcath_3_40_50\t0.81\t0.70\t0.62\t1\t21\t36\n"
                "s01_ref\tbb_ref\twave10_s1_ref\t0.71\t0.80\t0.34\t1\t741\t454\n",
                encoding="utf-8",
            )
            r_pseudo = _run_cli("--check-round", str(pseudo_tsv), "--json")
            self.assertEqual(r_pseudo.returncode, 2, r_pseudo.stdout)
            p_pseudo = json.loads(r_pseudo.stdout)
            self.assertEqual(p_pseudo["verdict"], "ROUND_FAILED")
            pseudo_rules = {i["rule"] for i in p_pseudo["issues"]}
            self.assertIn("BACKBONE_PSEUDOREPLICATION", pseudo_rules)
            self.assertIn("WHOLE_ENZYME_CLASH_SEVERE", pseudo_rules)
            self.assertIn("ROUND_FAILED_ZERO_PASS", pseudo_rules)

            # 3. Closed-loop dead holo (dual_iptm=0.06, m2_sushi4_c45=0, full_bare_clash_3A=866 -> exit 2)
            linked_tsv = tmp / "linked_dead.tsv"
            linked_tsv.write_text(
                "design_id\tapo_intra_domain_contacts\tapo_noncollapse_ok\tapo_pLDDT\tdual_iptm\tm2_sushi4_c45\tm1_n624_gly_c45\tfull_bare_clash_3A\n"
                "01_ntf2__L12__s02\t3\t1\t85.38\t0.06\t0\t7\t866\n"
                "03_s01__L16__ntf2\t0\t1\t85.59\t0.04\t21\t0\t164\n",
                encoding="utf-8",
            )
            r_lnk = _run_cli("--check-round", str(linked_tsv), "--json")
            self.assertEqual(r_lnk.returncode, 2, r_lnk.stdout)
            p_lnk = json.loads(r_lnk.stdout)
            self.assertEqual(p_lnk["verdict"], "ROUND_FAILED")
            self.assertIn("ROUND_FAILED_ZERO_PASS", {i["rule"] for i in p_lnk["issues"]})

            # 4. M2 0/14 AF3 screen (sushi4_ipTM=0.49 < 0.70 -> ROUND_FAILED_ZERO_PASS, exit 2)
            m2_fail_tsv = tmp / "m2_0_of_14.tsv"
            m2_fail_tsv.write_text(
                "design_id\tparent_backbone_id\tsushi4_ipTM\tarm2_binder_vs_target_iptm\tm2_sushi4_c45\tfusion_ctld_c45\tfull_bare_clash_3A\n"
                "s02_033_sol1\tbb1\t0.49\t0.42\t18\t0\t0\n"
                "s01_044_sol1\tbb2\t0.38\t0.31\t10\t0\t0\n",
                encoding="utf-8",
            )
            r_m2 = _run_cli("--check-round", str(m2_fail_tsv), "--json")
            self.assertEqual(r_m2.returncode, 2, r_m2.stdout)
            p_m2 = json.loads(r_m2.stdout)
            self.assertEqual(p_m2["verdict"], "ROUND_FAILED")
            self.assertIn("ROUND_FAILED_ZERO_PASS", {i["rule"] for i in p_m2["issues"]})

            # 5a. ASSAY_INVALID: positive control WT_Gal3C fails at 0.033 (exit 3)
            pos_fail_tsv = tmp / "wt_gal3c_broken.tsv"
            pos_fail_tsv.write_text(
                "design_id\tcontext\tbinder_id\tglyco_ipTM\tbinder_pLDDT\tm1_n624_gly_c45\tfull_bare_clash_3A\tbinds_glyco_ok\n"
                "01_WT_Gal3C_on_arm2\tarm2_a3g3f\tWT_LECTIN-Gal3C-C173S\t0.033\t85.0\t0\t0\t0\n"
                "02_cand_good\tarm2_a3g3f\tcand1\t0.72\t90.0\t25\t0\t1\n",
                encoding="utf-8",
            )
            r_pos = _run_cli("--check-round", str(pos_fail_tsv), "--json")
            self.assertEqual(r_pos.returncode, 3, r_pos.stdout)
            p_pos = json.loads(r_pos.stdout)
            self.assertEqual(p_pos["verdict"], "ASSAY_INVALID")
            self.assertIn("ASSAY_INVALID", {i["rule"] for i in p_pos["issues"]})

            # 5b. ASSAY_INVALID: negative control R186S passes unexpectedly (exit 3)
            neg_fail_tsv = tmp / "neg_ctrl_pass.tsv"
            neg_fail_tsv.write_text(
                "design_id\tcontext\tbinder_id\tglyco_ipTM\tbinder_pLDDT\tm1_n624_gly_c45\tfull_bare_clash_3A\tbinds_glyco_ok\n"
                "01_WT_Gal3C\tsushi4_a3g3f\tWT_LECTIN-Gal3C-C173S\t0.85\t90.4\t35\t0\t1\n"
                "02_WT_Gal3C_R186S\tsushi4_a3g3f\tWT_LECTIN-Gal3C-C173S-R186S\t0.55\t88.0\t22\t0\t1\n"
                "03_cand_good\tsushi4_a3g3f\tcand1\t0.70\t91.0\t28\t0\t1\n",
                encoding="utf-8",
            )
            r_neg = _run_cli("--check-round", str(neg_fail_tsv), "--json")
            self.assertEqual(r_neg.returncode, 3, r_neg.stdout)
            self.assertEqual(json.loads(r_neg.stdout)["verdict"], "ASSAY_INVALID")

    def test_check_round_accepts_valid_passing_fixtures_across_all_profiles(self) -> None:
        """Valid passing rounds across m1_pocket, m2_anchor, linked_fusion, and whole_enzyme_check return ACCEPTED (0)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # Valid m1_pocket
            m1_ok = tmp / "m1_ok.tsv"
            m1_ok.write_text(
                "design_id\tparent_backbone_id\tpos_ipTM\tpocket_overlap\tf_bur_distal\tapo_monomer_ok\tarm2_graft_clash_3A\tfull_bare_clash_3A\n"
                "m1_a\tbb1\t0.82\t0.75\t0.65\t1\t0\t0\n"
                "m1_b\tbb2\t0.78\t0.70\t0.61\t1\t0\t0\n"
                "m1_c\tbb3\t0.76\t0.68\t0.59\t1\t0\t0\n",
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("--check-round", str(m1_ok)).returncode, 0)

            # Valid m2_anchor
            m2_ok = tmp / "m2_ok.tsv"
            m2_ok.write_text(
                "design_id\tparent_backbone_id\tsushi4_ipTM\tarm2_binder_vs_target_iptm\tm2_sushi4_c45\tfusion_ctld_c45\tfull_bare_clash_3A\trg_norm\tglobularity_ok\n"
                "m2_a\tbb1\t0.84\t0.78\t28\t0\t0\t2.12\t1\n"
                "m2_b\tbb2\t0.79\t0.72\t22\t0\t0\t2.25\t1\n",
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("--check-round", str(m2_ok)).returncode, 0)

            # Valid linked_fusion
            lnk_ok = tmp / "lnk_ok.tsv"
            lnk_ok.write_text(
                "design_id\tapo_intra_domain_contacts\tapo_noncollapse_ok\tapo_pLDDT\tdual_iptm\tm2_sushi4_c45\tm1_n624_gly_c45\tfull_bare_clash_3A\n"
                "fus_01\t2\t1\t88.5\t0.68\t25\t18\t0\n"
                "fus_r5_ctl\t1\t1\t84.0\t0.10\t0\t0\t0\n",
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("--check-round", str(lnk_ok)).returncode, 0)

            # Valid whole_enzyme_check (AF3 + geometric map)
            we_af3_ok = tmp / "we_af3_ok.tsv"
            we_af3_ok.write_text(
                "design_id\tcontext\tbinder_id\tglyco_ipTM\tprotein_ipTM\toverall_ipTM\tbinder_pLDDT\tm1_n624_gly_c45\tm1_n624_hbonds\tm1_sushi4_c45\tm1_other_prot_c45\tpocket_overlap_vs_free\tfull_bare_clash_3A\tbinds_glyco_ok\n"
                "01_WT_Gal3C_on_sushi4_a3g3f\tsushi4_a3g3f\tWT_LECTIN-Gal3C-C173S\t0.85\t0.11\t0.60\t90.4\t35\t10\t0\t0\t0.25\t0\t1\n"
                "02_cand_on_sushi4_a3g3f\tsushi4_a3g3f\tcand_01\t0.71\t0.08\t0.55\t89.0\t24\t9\t0\t0\t0.70\t0\t1\n",
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("--check-round", str(we_af3_ok)).returncode, 0)

            we_map_ok = tmp / "we_map_ok.tsv"
            we_map_ok.write_text(
                "design_id\tsource_id\tfold_id\tpos_ipTM\tsugar_graft_rmsd\tdistal_lacnac_rmsd\tarm2_clash_3A\tfull_bare_clash_3A\n"
                "00_WT_Gal3C_C173S\twt_gal3c\twt_lectin\t0.57\t2.14\t1.01\t0\t282\n"
                "01_clean_cand\tcand_01\tcath_3_40_50\t0.81\t3.86\t0.73\t0\t0\n",
                encoding="utf-8",
            )
            self.assertEqual(_run_cli("--check-round", str(we_map_ok)).returncode, 0)

            # Map table with alignment drift > 6.0 A flags ALIGNMENT_DRIFT + ROUND_FAILED
            we_map_drift = tmp / "we_map_drift.tsv"
            we_map_drift.write_text(
                "design_id\tsource_id\tfold_id\tpos_ipTM\tsugar_graft_rmsd\tdistal_lacnac_rmsd\tarm2_clash_3A\tfull_bare_clash_3A\n"
                "01_drifted\tcand_01\tcath_3_40_50\t0.81\t7.42\t0.73\t0\t0\n",
                encoding="utf-8",
            )
            r_dr = _run_cli("--check-round", str(we_map_drift), "--json")
            self.assertEqual(r_dr.returncode, 2, r_dr.stdout)
            self.assertIn("ALIGNMENT_DRIFT", {i["rule"] for i in json.loads(r_dr.stdout)["issues"]})

    def test_linked_fusion_batch1_wt_lectin_candidate_ablation_controls_and_pro_waiver(self) -> None:
        """Verify all 3 WAVE10_BATCH1_FUSION_SPEC §4.2 linked_fusion upgrades + V3B_S4S5 32.5 A terminus rule."""
        gal3c_wt = argon.GAL3C_C173S_SEQ
        gal3c_7a = argon.GAL3C_C173S_7A_SEQ
        gal3c_r186s = argon.GAL3C_C173S_R186S_SEQ
        linker = "GGGGSGGGGS"
        m2_clean = "SKEEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"
        m2_clean_2 = "SREEILKEAERLKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAER"
        m2_r5 = "SKEEAAAEAERAKKLLKDEKSESEEEVENIVDQVLWEVEQEHTLSEEQREELRRELREHARKLLEKAEQ"

        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)

            # 1) Batch-1 WT_LECTIN candidates (sequence_track=wt_lectin_fusion & module_role=FUSION_BATCH1)
            #    + all 3 matched controls (double_null_ctl, arm_ablation_m1, arm_ablation_m2) -> ACCEPTED (0)
            b1_ok = tmp / "batch1_ok.tsv"
            b1_ok.write_text(
                "\t".join([
                    "design_id", "parent_backbone_id", "sequence_track", "module_role", "is_ctl", "control_type",
                    "sequence", "m2_pro_cnt", "linker_pro_cnt",
                    "dual_iptm", "dual_prot_ipTM", "dual_m1_glyco_ipTM", "dual_engagement_ok",
                    "m2_sushi4_c45", "m2_sushi5c_c45", "m2_s4s5_c45", "m1_n624_gly_c45",
                    "fusion_n523_gly_c45", "fusion_ctld_c45", "bare_m1_prot_c45", "stretch_frac",
                    "full_bare_clash_3A", "full994_clash_3A",
                    "apo_intra_domain_contacts", "apo_noncollapse_ok", "apo_m1_pLDDT", "apo_m2_pLDDT",
                    "homodimer_ipTM", "his6_dual_ok",
                ]) + "\n"
                + "\t".join([
                    "WT_LECTIN-Gal3C-L10-v3b01_R2", "v3b_s4s5_001", "wt_lectin_fusion", "FUSION_BATCH1", "0", "",
                    gal3c_wt + linker + m2_clean, "0", "0",
                    "0.74", "0.78", "0.71", "1",
                    "12", "8", "20", "24",
                    "0", "0", "3", "0.62",
                    "0", "0",
                    "2", "1", "91.0", "86.5",
                    "0.11", "1",
                ]) + "\n"
                + "\t".join([
                    "WT_LECTIN-v3b02_R3-L6-Gal3C", "v3b_s4s5_002", "other_track", "FUSION_BATCH1", "0", "",
                    m2_clean_2 + "GGGSGS" + gal3c_wt, "0", "0",
                    "0.71", "0.75", "0.68", "1",
                    "11", "7", "18", "21",
                    "0", "0", "4", "0.58",
                    "0", "0",
                    "1", "1", "90.5", "84.0",
                    "0.14", "1",
                ]) + "\n"
                + "\t".join([
                    "WT_LECTIN-Gal3C-7A_ctl-L10-v3b01_ctl_double_null", "v3b_s4s5_001", "wt_lectin_fusion", "FUSION_CTL", "1", "double_null_ctl",
                    gal3c_7a + linker + m2_r5, "0", "0",
                    "0.12", "0.14", "0.09", "0",
                    "0", "0", "0", "0",
                    "0", "0", "0", "0.50",
                    "0", "0",
                    "1", "1", "89.0", "80.0",
                    "0.10", "0",
                ]) + "\n"
                + "\t".join([
                    "WT_LECTIN-Gal3C-7A_ctl-L10-v3b01_ctl_m1_dead", "v3b_s4s5_001", "wt_lectin_fusion", "FUSION_CTL", "1", "arm_ablation_m1",
                    gal3c_7a + linker + m2_clean, "0", "0",
                    "0.69", "0.76", "0.08", "0",
                    "12", "8", "20", "0",
                    "0", "0", "0", "0.55",
                    "0", "0",
                    "1", "1", "89.0", "86.0",
                    "0.10", "0",
                ]) + "\n"
                + "\t".join([
                    "WT_LECTIN-Gal3C-WT-L10-v3b01_ctl_m2_dead", "v3b_s4s5_001", "wt_lectin_fusion", "FUSION_CTL", "1", "arm_ablation_m2",
                    gal3c_r186s + linker + m2_r5, "0", "0",
                    "0.64", "0.11", "0.72", "0",
                    "0", "0", "0", "25",
                    "0", "0", "0", "0.55",
                    "0", "0",
                    "1", "1", "90.0", "80.0",
                    "0.10", "0",
                ]) + "\n",
                encoding="utf-8",
            )
            r_ok = _run_cli(
                "--check-round", str(b1_ok), "--profile", "linked_fusion", "--min-pass-count", "2",
                "--check-sequences", str(b1_ok), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro",
                "--json",
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout)
            self.assertEqual(json.loads(r_ok.stdout)["verdict"], "ACCEPTED")

            # Without --allow-wt-lectin-pro, the same TSV MUST fail PRO_VIOLATION (exit 1)
            r_no_waiver = _run_cli(
                "--check-sequences", str(b1_ok), "--name-col", "design_id", "--forbid-sequon", "--json"
            )
            self.assertEqual(r_no_waiver.returncode, 1, r_no_waiver.stdout)
            self.assertIn("PRO_VIOLATION", {i["rule"] for i in json.loads(r_no_waiver.stdout)["issues"]})

            # 2) Ablation control failure cases -> ASSAY_INVALID (exit 3)
            for tag, ctype, d_ip, d_eng, m1_c, s4_c, s5_c in (
                ("m1_dead_leaks_gly", "arm_ablation_m1", "0.72", "0", "8", "12", "8"),
                ("m1_dead_dual_ok", "arm_ablation_m1", "0.72", "1", "0", "12", "8"),
                ("m2_dead_leaks_m2", "arm_ablation_m2", "0.65", "0", "20", "12", "8"),
                ("dbl_null_hi_ip", "double_null_ctl", "0.42", "0", "0", "0", "0"),
                ("dbl_null_leaks_m2", "double_null_ctl", "0.15", "0", "0", "12", "8"),
            ):
                bad_ctl = tmp / f"{tag}.tsv"
                bad_ctl.write_text(
                    "design_id\tis_ctl\tcontrol_type\tdual_iptm\tdual_engagement_ok\tm1_n624_gly_c45\tm2_sushi4_c45\tm2_sushi5c_c45\n"
                    f"WT_LECTIN-ctl_{tag}\t1\t{ctype}\t{d_ip}\t{d_eng}\t{m1_c}\t{s4_c}\t{s5_c}\n",
                    encoding="utf-8",
                )
                r_bad = _run_cli("--check-round", str(bad_ctl), "--profile", "linked_fusion", "--min-pass-count", "0", "--json")
                self.assertEqual(r_bad.returncode, 3, f"{tag}: {r_bad.stdout}")
                self.assertEqual(json.loads(r_bad.stdout)["verdict"], "ASSAY_INVALID")

            # 3) --allow-wt-lectin-pro strict rejection cases:
            #    (i) 10th Pro inside M2 or linker -> PRO_VIOLATION
            #    (ii) non-WT_LECTIN-* prefix containing Gal3C -> PRO_VIOLATION
            #    (iii) Cys inside WT_LECTIN-* -> CYS_VIOLATION
            #    (iv) N-X-S/T sequon inside WT_LECTIN-* with --forbid-sequon -> SEQUON_VIOLATION
            seq_cases = [
                ("pro_in_m2", "WT_LECTIN-Gal3C-L10-m2p", gal3c_wt + linker + "P" + m2_clean[1:], "PRO_VIOLATION"),
                ("pro_in_linker", "WT_LECTIN-Gal3C-Lp-m2", gal3c_wt + "GGPGGS" + m2_clean, "PRO_VIOLATION"),
                ("missing_prefix", "denovo_Gal3C-L10-m2", gal3c_wt + linker + m2_clean, "PRO_VIOLATION"),
                ("has_cys", "WT_LECTIN-Gal3C-L10-m2c", gal3c_wt + linker + "C" + m2_clean[1:], "CYS_VIOLATION"),
                ("has_sequon", "WT_LECTIN-Gal3C-L10-m2n", gal3c_wt + linker + "NAS" + m2_clean[3:], "SEQUON_VIOLATION"),
            ]
            for tag, did, seq_val, exp_rule in seq_cases:
                stsv = tmp / f"seq_{tag}.tsv"
                stsv.write_text(f"design_id\tsequence\n{did}\t{seq_val}\n", encoding="utf-8")
                r_s = _run_cli(
                    "--check-sequences", str(stsv), "--name-col", "design_id",
                    "--forbid-sequon", "--allow-wt-lectin-pro", "--json",
                )
                self.assertEqual(r_s.returncode, 1, f"{tag}: {r_s.stdout}")
                self.assertIn(exp_rule, {i["rule"] for i in json.loads(r_s.stdout)["issues"]}, tag)

            # 4) m2_anchor V3B_S4S5 32.5 A / >=34.0 A / >=10.0 A margin vs V3F_LCCL strict <=28.0 A
            v3b_ok = tmp / "v3b_325_ok.tsv"
            v3b_ok.write_text(
                "design_id\tparent_backbone_id\tactive_arm\tm2_v3b_pass\tprimary_ipTM\tctld_comp_ipTM\t"
                "glyco_3seed_mean_ipTM\tglyco_3seed_min_ipTM\tipSAE\tm2_sushi4_c45\tm2_sushi5c_c45\t"
                "fusion_ctld_c45\tfull_bare_clash_3A\ta3g3f_glycan_clash_3A\tholo_loop_clash_25A\t"
                "anchor_align_rmsd\tanchor_bsa\tbinder_pLDDT\tapo_pLDDT\tapo_ca_rmsd\tapo_monomer_ok\t"
                "homodimer_ipTM\treglyco_n624_accept\treglyco_n523_accept\td_term_n624_glycent\td_term_n523_ca\t"
                "term_rasa_complex\tn_ss_segments\tglobularity_ok\trg_norm\tmax_single_helix_frac\n"
                "v3b_01\tbb1\tV3B_S4S5\t1\t0.81\t0.78\t0.75\t0.71\t0.45\t12\t8\t0\t0\t0\t0\t0.55\t1300\t86\t84\t0.7\t1\t0.10\t0.90\t0.98\t31.5\t42.0\t0.62\t3\t1\t2.2\t0.38\n",
                encoding="utf-8",
            )
            r_v3b = _run_cli("--check-round", str(v3b_ok), "--profile", "m2_anchor", "--min-pass-count", "1", "--json")
            self.assertEqual(r_v3b.returncode, 0, r_v3b.stdout)

            v3b_bad_margin = tmp / "v3b_bad_margin.tsv"
            v3b_bad_margin.write_text(
                v3b_ok.read_text(encoding="utf-8").replace("\t31.5\t42.0\t", "\t31.5\t40.5\t"),
                encoding="utf-8",
            )
            r_v3b_bm = _run_cli("--check-round", str(v3b_bad_margin), "--profile", "m2_anchor", "--min-pass-count", "1", "--json")
            self.assertEqual(r_v3b_bm.returncode, 2, r_v3b_bm.stdout)

    def test_de_m1a_wt_lectin_native_pro_and_round_classification(self) -> None:
        """Verify DE-M1A WT_LECTIN-Gal3C-DE_* native Pro + 7-pocket lock and non-control round classification."""
        gal3c_wt = argon.GAL3C_C173S_SEQ
        gal3c_7a = argon.GAL3C_C173S_7A_SEQ
        # Mutate outer-groove residue idx0=31 (non-Pro, non-pocket) cleanly -> still 0 Cys, exact 9 native Pros, 0 sequon
        de_chars = list(gal3c_wt)
        de_chars[31] = "E" if gal3c_wt[31] != "E" else "D"
        de_seq = "".join(de_chars)
        # Bad pocket mutation at canonical pocket idx0=44
        bad_pocket_chars = list(de_seq)
        bad_pocket_chars[44] = "A"
        bad_pocket_seq = "".join(bad_pocket_chars)
        # Bad 10th Pro at outer-groove idx0=31
        bad_pro_chars = list(gal3c_wt)
        bad_pro_chars[31] = "P"
        bad_pro_seq = "".join(bad_pro_chars)

        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            hdr = (
                "design_id\tmodule_role\tsequence_track\tparent_wt_id\tis_ctl\tcontrol_type\tsequence\t"
                "a3g3f_glyco_ipTM\tglyco_3seed_mean_ipTM\tglyco_3seed_min_ipTM\tbare_S4_ipTM\t"
                "m1_n624_gly_c45\tfull_bare_clash_3A\tfull994_clash_3A\tfull994_glyco_ipTM\tfull994_n624_gly_c45\t"
                "dual_n523_gly_c45\tbinder_pLDDT\tapo_pLDDT\tapo_ca_rmsd\t"
                "globularity_ok\trg_norm\tmax_single_helix_frac\thard_rejected\tde_m1a_pass\n"
            )
            ok_tsv = tmp / "de_m1a_summary.tsv"
            ok_tsv.write_text(
                hdr
                + f"WT_LECTIN-Gal3C-DE_g01_c01\tM1_DE_M1A\twt_lectin_de_m1a\tWT_LECTIN-Gal3C-C173S\t0\t\t{de_seq}\t0.91\t0.89\t0.86\t0.11\t38\t0\t0\t0.35\t42\t0\t90.0\t91.5\t0.30\t1\t2.14\t0.00\t0\t1\n"
                + f"WT_LECTIN-Gal3C-C173S\tM1_DE_M1A\twt_lectin_de_m1a\tWT_LECTIN-Gal3C-C173S\t0\twt_baseline\t{gal3c_wt}\t0.92\t0.89\t0.87\t0.11\t40\t0\t0\t0.35\t42\t0\t88.0\t92.0\t0.28\t1\t2.15\t0.00\t0\t0\n"
                + f"WT_LECTIN-Gal3C-7A_ctl\tM1_DE_M1A\twt_lectin_7a_ctl\tWT_LECTIN-Gal3C-C173S\t1\tgal3c_7a_ctl\t{gal3c_7a}\t0.05\t0.06\t0.05\t0.09\t0\t0\t0\t0.03\t0\t0\t80.0\t81.0\t1.50\t1\t2.16\t0.00\t1\t0\n",
                encoding="utf-8",
            )
            # --profile auto MUST auto-detect DE-M1A as m1_pocket (despite rg_norm/globularity_ok) and return ACCEPTED (exit 0)
            r_ok = _run_cli(
                "--check-round", str(ok_tsv), "--profile", "auto", "--min-pass-count", "1",
                "--check-sequences", str(ok_tsv), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro",
                "--json",
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout)
            payload = json.loads(r_ok.stdout)
            self.assertEqual(payload["verdict"], "ACCEPTED")
            rv, r_iss, r_stats = argon.check_round_tsv(ok_tsv, round_profile="auto", min_pass_count=1)
            self.assertEqual(rv, "ACCEPTED", r_iss)
            self.assertEqual(r_stats["profile"], "m1_pocket")
            self.assertEqual(r_stats["positive_controls"], 1)
            self.assertEqual(r_stats["negative_controls"], 1)
            self.assertEqual(r_stats["candidate_rows"], 1)
            self.assertEqual(r_stats["passing_candidates"], 1)

            # Failing DE-M1A candidates: (a) de_m1a_pass=0 / full994=0.03 / clash=10, (b) full994_n624_gly_c45=20 < 25, (c) full994_glyco_ipTM=0.29 < 0.30 -> exit 2
            for tag, f994_ip, f994_c45, f994_cl, dpass in (
                ("fail_clash", "0.03", "0", "10", "0"),
                ("fail_low_c45", "0.35", "20", "0", "1"),
                ("fail_low_ip", "0.29", "35", "0", "1"),
            ):
                fail_tsv = tmp / f"de_m1a_{tag}.tsv"
                fail_tsv.write_text(
                    hdr
                    + f"WT_LECTIN-Gal3C-DE_g01_c02\tM1_DE_M1A\twt_lectin_de_m1a\tWT_LECTIN-Gal3C-C173S\t0\t\t{de_seq}\t0.92\t0.88\t0.85\t0.13\t36\t0\t{f994_cl}\t{f994_ip}\t{f994_c45}\t0\t87.3\t92.5\t0.24\t1\t2.15\t0.00\t0\t{dpass}\n"
                    + f"WT_LECTIN-Gal3C-C173S\tM1_DE_M1A\twt_lectin_de_m1a\tWT_LECTIN-Gal3C-C173S\t0\twt_baseline\t{gal3c_wt}\t0.92\t0.89\t0.87\t0.11\t40\t0\t0\t0.35\t42\t0\t88.0\t92.0\t0.28\t1\t2.15\t0.00\t0\t0\n"
                    + f"WT_LECTIN-Gal3C-7A_ctl\tM1_DE_M1A\twt_lectin_7a_ctl\tWT_LECTIN-Gal3C-C173S\t1\tgal3c_7a_ctl\t{gal3c_7a}\t0.05\t0.06\t0.05\t0.09\t0\t0\t0\t0.03\t0\t0\t80.0\t81.0\t1.50\t1\t2.16\t0.00\t1\t0\n",
                    encoding="utf-8",
                )
                r_fail = _run_cli("--check-round", str(fail_tsv), "--profile", "auto", "--min-pass-count", "1", "--json")
                self.assertEqual(r_fail.returncode, 2, f"{tag}: {r_fail.stdout}")
                self.assertEqual(json.loads(r_fail.stdout)["verdict"], "ROUND_FAILED")

            # Broken negative control (gal3c_7a_ctl a3g3f_glyco_ipTM=0.45 >= 0.35) -> exit 3 (ASSAY_INVALID)
            bad_neg = tmp / "de_m1a_bad_neg.tsv"
            bad_neg.write_text(
                hdr
                + f"WT_LECTIN-Gal3C-7A_ctl\tM1_DE_M1A\twt_lectin_7a_ctl\tWT_LECTIN-Gal3C-C173S\t1\tgal3c_7a_ctl\t{gal3c_7a}\t0.45\t0.42\t0.40\t0.09\t0\t0\t0\t0.04\t0\t0\t80.0\t81.0\t1.50\t1\t2.16\t0.00\t1\t0\n",
                encoding="utf-8",
            )
            r_bn = _run_cli("--check-round", str(bad_neg), "--profile", "auto", "--min-pass-count", "0", "--json")
            self.assertEqual(r_bn.returncode, 3, r_bn.stdout)
            self.assertEqual(json.loads(r_bn.stdout)["verdict"], "ASSAY_INVALID")

            # Broken positive control (wt_baseline a3g3f_glyco_ipTM=0.10 < 0.40) -> exit 3 (ASSAY_INVALID)
            bad_pos = tmp / "de_m1a_bad_pos.tsv"
            bad_pos.write_text(
                hdr
                + f"WT_LECTIN-Gal3C-C173S\tM1_DE_M1A\twt_lectin_de_m1a\tWT_LECTIN-Gal3C-C173S\t0\twt_baseline\t{gal3c_wt}\t0.10\t0.12\t0.10\t0.11\t40\t0\t0\t0.35\t42\t0\t88.0\t92.0\t0.28\t1\t2.15\t0.00\t0\t0\n",
                encoding="utf-8",
            )
            r_bp = _run_cli("--check-round", str(bad_pos), "--profile", "auto", "--min-pass-count", "0", "--json")
            self.assertEqual(r_bp.returncode, 3, r_bp.stdout)
            self.assertEqual(json.loads(r_bp.stdout)["verdict"], "ASSAY_INVALID")

            # Direct unit check of _classify_round_row
            self.assertEqual(
                argon._classify_round_row(
                    {"design_id": "WT_LECTIN-Gal3C-C173S", "module_role": "M1_DE_M1A", "sequence_track": "wt_lectin_de_m1a", "is_ctl": "0", "control_type": "wt_baseline"},
                    profile="m1_pocket",
                ),
                (True, False, False),
            )
            self.assertEqual(
                argon._classify_round_row(
                    {"design_id": "WT_LECTIN-Gal3C-7A_ctl", "module_role": "M1_DE_M1A", "sequence_track": "wt_lectin_7a_ctl", "is_ctl": "1", "control_type": "gal3c_7a_ctl"},
                    profile="m1_pocket",
                ),
                (False, True, False),
            )
            self.assertEqual(
                argon._classify_round_row(
                    {"design_id": "WT_LECTIN-Gal3C-DE_g01_c01", "module_role": "M1_DE_M1A", "sequence_track": "wt_lectin_de_m1a", "parent_wt_id": "WT_LECTIN-Gal3C-C173S", "is_ctl": "0", "control_type": ""},
                    profile="m1_pocket",
                ),
                (False, False, False),
            )

            # Mutated canonical pocket or 10th Pro MUST be rejected under --allow-wt-lectin-pro!
            for tag, bad_seq in (("mut_pocket", bad_pocket_seq), ("extra_pro", bad_pro_seq)):
                bad_tsv = tmp / f"{tag}.tsv"
                bad_tsv.write_text(
                    "design_id\tmodule_role\tsequence_track\tis_ctl\tsequence\n"
                    f"WT_LECTIN-Gal3C-DE_{tag}\tM1_DE_M1A\twt_lectin_de_m1a\t0\t{bad_seq}\n",
                    encoding="utf-8",
                )
                r_bad = _run_cli(
                    "--check-sequences", str(bad_tsv), "--name-col", "design_id",
                    "--forbid-sequon", "--allow-wt-lectin-pro", "--json",
                )
                self.assertEqual(r_bad.returncode, 1, f"{tag}: {r_bad.stdout}")
                self.assertIn("PRO_VIOLATION", {i["rule"] for i in json.loads(r_bad.stdout)["issues"]}, tag)

    def test_linked_fusion_prefers_m2_ctld_c45_over_fusion_ctld_c45(self) -> None:
        """Verify linked_fusion accepts m2_ctld_c45=0 with fusion_ctld_c45=98 and rejects m2_ctld_c45=5."""
        hdr = (
            "design_id\tparent_backbone_id\tsequence_track\tmodule_role\tis_ctl\tcontrol_type\t"
            "dual_iptm\tdual_prot_ipTM\tdual_m1_glyco_ipTM\tdual_engagement_ok\t"
            "m2_sushi4_c45\tm2_sushi5c_c45\tm2_s4s5_c45\tm1_n624_gly_c45\t"
            "fusion_n523_gly_c45\tm2_ctld_c45\tfusion_ctld_c45\tbare_m1_prot_c45\tstretch_frac\t"
            "full_bare_clash_3A\tfull994_clash_3A\this6_dual_ok\tapo_noncollapse_ok\tapo_m1_pLDDT\tapo_m2_pLDDT\thomodimer_ipTM\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            ok_tsv = tmp / "lf_m2_ctld_ok.tsv"
            ok_tsv.write_text(
                hdr
                + "WT_LECTIN-Gal3C__099__DEg4v1\tv3b_s4s5_099\twt_lectin_fusion\tFUSION_BATCH1\t0\t\t"
                + "0.70\t0.74\t0.66\t1\t14\t9\t23\t22\t0\t0\t98\t3\t0.60\t0\t0\t1\t1\t90.0\t84.0\t0.12\n",
                encoding="utf-8",
            )
            r_ok = _run_cli("--check-round", str(ok_tsv), "--profile", "linked_fusion", "--min-pass-count", "1", "--json")
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout)
            self.assertEqual(json.loads(r_ok.stdout)["verdict"], "ACCEPTED")

            bad_tsv = tmp / "lf_m2_ctld_bad.tsv"
            bad_tsv.write_text(
                hdr
                + "WT_LECTIN-Gal3C__099__DEg4v1\tv3b_s4s5_099\twt_lectin_fusion\tFUSION_BATCH1\t0\t\t"
                + "0.70\t0.74\t0.66\t1\t14\t9\t23\t22\t0\t5\t5\t3\t0.60\t0\t0\t1\t1\t90.0\t84.0\t0.12\n",
                encoding="utf-8",
            )
            r_bad = _run_cli("--check-round", str(bad_tsv), "--profile", "linked_fusion", "--min-pass-count", "1", "--json")
            self.assertEqual(r_bad.returncode, 2, r_bad.stdout)
            self.assertEqual(json.loads(r_bad.stdout)["verdict"], "ROUND_FAILED")

    def test_linked_fusion_dumbbell_rg_m2_bridge_ctl_and_dual_evolved_m1_pro(self) -> None:
        """Verify linked_fusion skips monomer rg_norm/globularity_ok, requires S4>=10&S5c>=6 for M2 ctl leak, and accepts DE-M1A inside multi-domain fusions."""
        wt = argon.GAL3C_C173S_SEQ
        c03_l = list(wt)
        for pos1, aa in ((1, "D"), (52, "M"), (65, "A"), (71, "F"), (73, "D")):
            c03_l[pos1 - 1] = aa
        c03_m1 = "".join(c03_l)
        m2_clean = "VTLTATASATSVTLSVTGLEDGKYELQFTNGDTFSASTTIEAKNGKAETTITGLNSGSTYTFELIKDGKVLATVTVNTD"
        fus_seq = m2_clean + "DSASSS" + c03_m1  # 223 aa, m1_start=86, m1_end=223
        fus_7a = m2_clean + "DSASSS" + ("D" + argon.GAL3C_C173S_7A_SEQ[1:])

        hdr = (
            "design_id\tparent_backbone_id\tsequence_track\tmodule_role\tis_ctl\tcontrol_type\t"
            "sequence\tm1_start\tm1_end\tm2_pro_cnt\tlinker_pro_cnt\t"
            "dual_iptm\tdual_prot_ipTM\tdual_m1_glyco_ipTM\tdual_engagement_ok\t"
            "m2_sushi4_c45\tm2_sushi5c_c45\tm2_s4s5_c45\tm1_n624_gly_c45\t"
            "fusion_n523_gly_c45\tm2_ctld_c45\tbare_m1_prot_c45\tstretch_frac\t"
            "full_bare_clash_3A\tfull994_clash_3A\this6_dual_ok\tapo_noncollapse_ok\tapo_m1_pLDDT\tapo_m2_pLDDT\thomodimer_ipTM\t"
            "rg_norm\tglobularity_ok\tmax_single_helix_frac\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            # 1) Dumbbell candidate (rg_norm=3.05, globularity_ok=0, max_helix=0.0) + unbound double_null (s4=18, s5c=0, dual_iptm=0.06)
            #    + dual-evolved Gal3C-DE sequence -> ACCEPTED (exit 0)!
            ok_tsv = tmp / "dual_ev_ok.tsv"
            ok_tsv.write_text(
                hdr
                + f"WT_LECTIN-Gal3C-DEg08c03__099_R2__DSASSS\tv3b_s4s5_099\twt_lectin_fusion\tFUSION_BATCH1\t0\t\t"
                + f"{fus_seq}\t86\t223\t0\t0\t0.70\t0.74\t0.66\t1\t14\t9\t23\t22\t0\t0\t3\t0.62\t0\t0\t1\t1\t90.0\t84.0\t0.12\t3.05\t0\t0.00\n"
                + f"WT_LECTIN-Gal3C-7A__099_R5__DSASSS_ctl_double_null\tv3b_s4s5_099\twt_lectin_fusion\tFUSION_CTL\t1\tdouble_null_ctl\t"
                + f"{fus_7a}\t86\t223\t0\t0\t0.06\t0.09\t0.04\t0\t18\t0\t18\t0\t0\t0\t0\t0.50\t0\t0\t0\t1\t88.0\t82.0\t0.10\t2.98\t0\t0.00\n",
                encoding="utf-8",
            )
            r_ok = _run_cli(
                "--check-round", str(ok_tsv), "--profile", "linked_fusion", "--min-pass-count", "1",
                "--check-sequences", str(ok_tsv), "--name-col", "design_id", "--forbid-sequon", "--allow-wt-lectin-pro",
                "--json",
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout)
            self.assertEqual(json.loads(r_ok.stdout)["verdict"], "ACCEPTED")

            # 2) max_single_helix_frac > 0.55 on linked_fusion STILL triggers FOLD_ROD_OR_UNFOLDED (NEEDS_FIX exit 1)
            bad_hlx = tmp / "bad_hlx.tsv"
            bad_hlx.write_text(ok_tsv.read_text(encoding="utf-8").replace("\t3.05\t0\t0.00\n", "\t3.05\t0\t0.65\n"), encoding="utf-8")
            r_hlx = _run_cli("--check-round", str(bad_hlx), "--profile", "linked_fusion", "--min-pass-count", "1", "--json")
            self.assertEqual(r_hlx.returncode, 1, r_hlx.stdout)
            self.assertIn("FOLD_ROD_OR_UNFOLDED", {i["rule"] for i in json.loads(r_hlx.stdout)["issues"]})

            # 3) arm_ablation_m2 without s4/s5c columns but bare_prot_ipTM >= 0.35 triggers ASSAY_INVALID (exit 3)
            bare_leak = tmp / "bare_leak.tsv"
            bare_leak.write_text(
                "design_id\tis_ctl\tcontrol_type\tdual_iptm\tdual_engagement_ok\tbare_prot_ipTM\n"
                "WT_LECTIN-ctl_m2_bare\t1\tarm_ablation_m2\t0.10\t0\t0.45\n",
                encoding="utf-8",
            )
            r_bl = _run_cli("--check-round", str(bare_leak), "--profile", "linked_fusion", "--min-pass-count", "0", "--json")
            self.assertEqual(r_bl.returncode, 3, r_bl.stdout)

            # 4) Mutated canonical pocket inside dual-evolved M1 span or extra Pro in M2 fails PRO_VIOLATION (exit 1)
            bad_pok_m1 = c03_m1[:44] + "A" + c03_m1[45:]
            for tag, bseq in (
                ("bad_pocket_fus", m2_clean + "DSASSS" + bad_pok_m1),
                ("extra_pro_m2_fus", ("P" + m2_clean[1:]) + "DSASSS" + c03_m1),
            ):
                bt = tmp / f"{tag}.tsv"
                bt.write_text(
                    "design_id\tis_ctl\tsequence\tm1_start\tm1_end\n"
                    f"WT_LECTIN-Gal3C-DE_{tag}\t0\t{bseq}\t86\t223\n",
                    encoding="utf-8",
                )
                r_s = _run_cli(
                    "--check-sequences", str(bt), "--name-col", "design_id",
                    "--forbid-sequon", "--allow-wt-lectin-pro", "--json",
                )
                self.assertEqual(r_s.returncode, 1, f"{tag}: {r_s.stdout}")
                self.assertIn("PRO_VIOLATION", {i["rule"] for i in json.loads(r_s.stdout)["issues"]}, tag)


if __name__ == "__main__":
    unittest.main()
