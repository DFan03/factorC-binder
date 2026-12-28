"""Unit tests for C · Carbon's firewalled DeepSeek CLI (`carbon_deepseek.py`).

Compatible with both `pytest -q tests/test_carbon_firewall.py` and stdlib
`python3 -m unittest tests/test_carbon_firewall.py` (inside restricted sandboxes).
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import pytest  # type: ignore
except ImportError:  # pragma: no cover - stdlib fallback when pytest is outside sandbox
    pytest = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "agents" / "carbon-literature" / "tools" / "carbon_deepseek.py"
FASTA_PATH = REPO_ROOT / "reference" / "p28175.fasta"


def _load_carbon_module():
    spec = importlib.util.spec_from_file_location("carbon_deepseek", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


carbon = _load_carbon_module()

FORBIDDEN_PROMPTS = [
    "Summarize glycosylation occupancy of UniProt P28175.",
    "Design binders against Tachypleus tridentatus sushi domains.",
    "Check sequon motif CTTNGT steric clash.",
    "Compare against MS_STANDARD glycoform table.",
    "Inspect <DATA_ROOT>/pd/inputs/factorC/ms/report.tsv.",
    "Read ms_data_incoming/batch01.mzML peaks.",
    "Parse Orbitrap file sample_run01.raw for glycopeptides.",
    "Open /ms/occupancy_summary.tsv and extract sites.",
]


class TestCarbonFirewall(unittest.TestCase):
    def test_firewall_blocks_company_terms_in_prompt(self):
        for forbidden_prompt in FORBIDDEN_PROMPTS:
            with self.subTest(prompt=forbidden_prompt):
                with self.assertRaises(carbon.FirewallViolationError):
                    carbon.scan_for_company_data(forbidden_prompt, [])
                rc = carbon.main(["--dry-run", "--prompt", forbidden_prompt])
                self.assertNotEqual(rc, 0)

    def test_firewall_blocks_p28175_25aa_substring(self):
        self.assertTrue(FASTA_PATH.is_file(), "Expected reference/p28175.fasta in repository")
        lines = FASTA_PATH.read_text(encoding="utf-8").splitlines()
        full_seq = "".join(line.strip() for line in lines if not line.startswith(">"))
        # Pick an interior 25-aa window without CTTNGT to test pure >=25-aa k-mer blocking.
        sub_25 = full_seq[120:145]
        self.assertEqual(len(sub_25), 25)
        self.assertNotIn("CTTNGT", sub_25)

        wrapped = f"{sub_25[:12]}\n{sub_25[12:]}"
        with self.assertRaises(carbon.FirewallViolationError) as ctx:
            carbon.scan_for_company_data(f"Evaluate binder interface against:\n{wrapped}", [])
        self.assertIn(">=25-aa", str(ctx.exception))

    def test_firewall_blocks_ms_context_path_and_content(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ms_dir = tmp_path / "ms"
            ms_dir.mkdir()
            ms_file = ms_dir / "clean_looking_name.txt"
            ms_file.write_text("Completely generic text.", encoding="utf-8")

            # Blocked by `/ms/` path segment even when file content is benign.
            rc_path = carbon.main(["--dry-run", "-c", str(ms_file), "--prompt", "Summarize text."])
            self.assertNotEqual(rc_path, 0)

            # Blocked by context file content even when filename is benign.
            secret_ctx = tmp_path / "notes.txt"
            secret_ctx.write_text("Reference standard: MS_STANDARD and P28175.", encoding="utf-8")
            rc_content = carbon.main(
                ["--dry-run", "-c", str(secret_ctx), "--prompt", "Summarize text."]
            )
            self.assertNotEqual(rc_content, 0)

    def test_model_gate_blocks_v4_pro_without_allow_pro(self):
        rc_blocked = carbon.main(
            ["--dry-run", "--model", "deepseek-v4-pro", "--prompt", "Public ProteinMPNN paper."]
        )
        self.assertNotEqual(rc_blocked, 0)

        rc_allowed = carbon.main(
            [
                "--dry-run",
                "--model",
                "deepseek-v4-pro",
                "--allow-pro",
                "--prompt",
                "Public ProteinMPNN paper.",
            ]
        )
        self.assertEqual(rc_allowed, 0)

    def test_clean_public_prompt_passes_dry_run_and_never_leaks_key(self):
        sentinel_key = "REDACTED_API_KEY"
        env = dict(os.environ)
        env["DEEPSEEK_API_KEY"] = sentinel_key

        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            pub_paper = tmp_path / "watson2023_excerpt.txt"
            pub_paper.write_text(
                "RFdiffusion generates de novo protein backbones followed by ProteinMPNN at T=0.1 "
                "and LC/MS/MS intact-mass confirmation of purified monomers.",
                encoding="utf-8",
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--dry-run",
                    "--json",
                    "-c",
                    str(pub_paper),
                    "--prompt",
                    "Extract sampling_temp and validation methods as JSON.",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn(sentinel_key, proc.stdout)
            self.assertNotIn(sentinel_key, proc.stderr)

            meta = json.loads(proc.stdout)
            self.assertEqual(meta["firewall"], "PASS")
            self.assertEqual(meta["model"], "deepseek-flash")
            self.assertTrue(meta["json_mode"])

            # Blocked error output also redacts any accidental secret string.
            proc_blocked = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--dry-run",
                    "--prompt",
                    f"Forbidden P28175 prompt with {sentinel_key}",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertNotEqual(proc_blocked.returncode, 0)
            self.assertNotIn(sentinel_key, proc_blocked.stdout)
            self.assertNotIn(sentinel_key, proc_blocked.stderr)

    def test_batch_jsonl_dry_run_and_firewall_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            clean_in = tmp_path / "clean_batch.jsonl"
            out_jsonl = tmp_path / "out.jsonl"
            clean_in.write_text(
                json.dumps(
                    {"id": "p1", "abstract": "De novo helical bundle binder design with SolubleMPNN."}
                )
                + "\n"
                + json.dumps(
                    {"id": "p2", "abstract": "AlphaFold3 interface confidence scoring benchmarks."}
                )
                + "\n",
                encoding="utf-8",
            )
            out_jsonl.write_text(
                json.dumps({"id": "p1", "status": "ok", "content": "{}"}) + "\n",
                encoding="utf-8",
            )

            rc_ok = carbon.main(
                [
                    "--dry-run",
                    "--batch-jsonl",
                    str(clean_in),
                    "--out-jsonl",
                    str(out_jsonl),
                    "--workers",
                    "64",
                    "--json",
                ]
            )
            self.assertEqual(rc_ok, 0)

            poisoned_in = tmp_path / "poisoned_batch.jsonl"
            poisoned_in.write_text(
                json.dumps({"id": "p1", "abstract": "Public abstract."})
                + "\n"
                + json.dumps({"id": "p2", "abstract": "Contains Factor C sequon CTTNGT."})
                + "\n",
                encoding="utf-8",
            )
            rc_bad = carbon.main(
                [
                    "--dry-run",
                    "--batch-jsonl",
                    str(poisoned_in),
                    "--out-jsonl",
                    str(tmp_path / "out_bad.jsonl"),
                    "--workers",
                    "8",
                ]
            )
            self.assertNotEqual(rc_bad, 0)


if __name__ == "__main__":
    unittest.main()
