#!/usr/bin/env python3
"""Deterministically rename specialist agents and update config/doc references.

Rename map (PI-approved 2026-12-01):
  platinum        -> scientist
  argon           -> auditor
  neon            -> coder
  hydrogen        -> writer
  helium          -> illustrator
  krypton         -> visualizer   (if ~/.gemini/agents/krypton exists)
  carbon          -> researcher
  silicon         -> scout
  colab-secretary -> watcher

Safety guarantees:
  - Never alters Gemini 4 model IDs or model family names (gemini-4-neon-high, etc.).
  - Never alters Python script, class, skill-dir, or repo agent-dir names
    (argon_audit.py, carbon_deepseek.py, KryptonCartoonViewer, agents/argon-reviewer/, etc.).
  - Never alters chemical terms (hydrogen bond, hydrogen mass, etc.).
  - Never touches docs/HANDOFF.md archive.
  - Supports --dry-run and is idempotent on repeated runs.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

RENAME_MAP: dict[str, str] = {
    "platinum": "scientist",
    "argon": "auditor",
    "neon": "coder",
    "hydrogen": "writer",
    "helium": "illustrator",
    "krypton": "visualizer",
    "carbon": "researcher",
    "silicon": "scout",
    "colab-secretary": "watcher",
}

TYPE_NAME_MAP: dict[str, str] = {
    "neon-coder": "coder",
    "hydrogen-docs": "writer-docs",
    "helium": "illustrator",
}

# Exact header replacements for AGENT.md and memory.md inside ~/.gemini/agents/<new>/
HEADER_REPLACEMENTS: list[tuple[str, str]] = [
    ("# Platinum (`Pt`)", "# Scientist (formerly Platinum)"),
    ("# Argon (`Ar`)", "# Auditor (formerly Argon)"),
    ("# Neon (`Ne`)", "# Coder (formerly Neon)"),
    ("# Hydrogen (`H`)", "# Writer (formerly Hydrogen)"),
    ("# Helium (`He`)", "# Illustrator (formerly Helium)"),
    ("# Krypton (`Kr`)", "# Visualizer (formerly Krypton)"),
    ("# Carbon (`C`)", "# Researcher (formerly Carbon)"),
    ("# Silicon (`Si`)", "# Scout (formerly Silicon)"),
    ("# Hydrogen-Colab-Secretary", "# Watcher (formerly Colab-Secretary)"),
    ("# Platinum Memory", "# Scientist Memory"),
    ("# Argon Memory", "# Auditor Memory"),
    ("# Neon Memory", "# Coder Memory"),
    ("# Hydrogen Memory", "# Writer Memory"),
    ("# Helium Memory", "# Illustrator Memory"),
    ("# Krypton Memory", "# Visualizer Memory"),
    ("# Carbon Memory", "# Researcher Memory"),
    ("# Silicon Memory", "# Scout Memory"),
    ("# Colab-Secretary Memory", "# Watcher Memory"),
]

# Protected patterns that MUST NOT be rewritten when replacing role names.
PROTECTED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"gemini-4-[a-z0-9-|{}]+"),
    re.compile(r"`carbon`/`neon`"),
    re.compile(r"`hydrogen`\s+family", re.IGNORECASE),
    re.compile(r"`argon`\s+model\s+family", re.IGNORECASE),
    re.compile(r"\bhydrogen\s+family\b", re.IGNORECASE),
    re.compile(r"\bhydrogen\s+is\s+the\s+flash\s+tier\b", re.IGNORECASE),
    re.compile(r"\ba\s+neon\s+model\b", re.IGNORECASE),
    re.compile(r"\bhydrogen\s+(?:bond|mass|atom)", re.IGNORECASE),
    re.compile(r"~?/\.gemini/skills/colab-secretary(?:/[A-Za-z0-9_./-]+)?"),
    re.compile(r"\.?/?agents/[a-z0-9_-]+(?:/[A-Za-z0-9_./{},*-]+)*"),
    re.compile(r"\.agents/skills/[a-z0-9_-]+(?:/[A-Za-z0-9_./-]+)?"),
    re.compile(r"\b[A-Za-z0-9_]*argon_audit[A-Za-z0-9_.]*"),
    re.compile(r"\bcarbon_deepseek\.py\b"),
    re.compile(r"\bKryptonCartoonViewer\b"),
    re.compile(r"\bcolab_secretary_status\.py\b"),
    re.compile(r"^name:\s*colab-secretary$", re.MULTILINE),
    re.compile(r"\(formerly [^)]+\)"),
    re.compile(r"\bArgon-1\b"),
]

# Ordered longest/compound patterns first.
ROLE_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bHydrogen-Colab-Secretary\b"), "Watcher"),
    (re.compile(r"\bColab-Secretary\b"), "Watcher"),
    (re.compile(r"\bcolab-secretary\b"), "watcher"),
    (re.compile(r"\bHydrogen Watcher\b"), "Watcher"),
    (re.compile(r"\bPlatinum\b"), "Scientist"),
    (re.compile(r"\bplatinum\b"), "scientist"),
    (re.compile(r"\bArgon\b"), "Auditor"),
    (re.compile(r"\bargon\b"), "auditor"),
    (re.compile(r"\bNeon\b"), "Coder"),
    (re.compile(r"\bneon\b"), "coder"),
    (re.compile(r"\bHydrogen\b"), "Writer"),
    (re.compile(r"\bhydrogen\b"), "writer"),
    (re.compile(r"\bHelium\b"), "Illustrator"),
    (re.compile(r"\bhelium\b"), "illustrator"),
    (re.compile(r"\bKrypton\b"), "Visualizer"),
    (re.compile(r"\bkrypton\b"), "visualizer"),
    (re.compile(r"\bCarbon\b"), "Researcher"),
    (re.compile(r"\bcarbon\b"), "researcher"),
    (re.compile(r"\bSilicon\b"), "Scout"),
    (re.compile(r"\bsilicon\b"), "scout"),
]


def rewrite_text(text: str) -> str:
    """Rewrite role names and ~/.gemini/agents/<old> paths while masking protected spans."""
    updated = text

    # 1. Update ~/.gemini/agents/<old> paths first (including directory paths to scripts).
    for old, new in RENAME_MAP.items():
        updated = re.sub(
            rf"(~/\.gemini/agents/|/\.gemini/agents/){re.escape(old)}\b",
            rf"\g<1>{new}",
            updated,
        )

    # 2. Mask protected spans (and apply headers AFTER role replacement or mask them).
    protected: list[str] = []

    def _mask_str(val: str) -> str:
        idx = len(protected)
        protected.append(val)
        return f"\x00PROT_{idx}\x00"

    def _mask(match: re.Match[str]) -> str:
        return _mask_str(match.group(0))

    for old_hdr, new_hdr in HEADER_REPLACEMENTS:
        if old_hdr in updated:
            updated = updated.replace(old_hdr, _mask_str(new_hdr))
    for old_tn, new_tn in TYPE_NAME_MAP.items():
        updated = updated.replace(f'TypeName="{old_tn}"', f'TypeName="{new_tn}"')

    for pat in PROTECTED_PATTERNS:
        updated = pat.sub(_mask, updated)

    # 3. Replace role names.
    for pat, repl in ROLE_REPLACEMENTS:
        updated = pat.sub(repl, updated)

    # 4. Unmask protected spans.
    for idx, original in enumerate(protected):
        updated = updated.replace(f"\x00PROT_{idx}\x00", original)

    return updated


def update_settings_json(path: Path, old_name: str, new_name: str, dry_run: bool) -> dict:
    """Update settings.json preserving exact model and effort settings."""
    data = json.loads(path.read_text(encoding="utf-8"))
    snapshot = {
        "old_name": old_name,
        "new_name": new_name,
        "model": data.get("model"),
        "model_effort_cap": data.get("model_effort_cap"),
        "model_alternatives": data.get("model_alternatives"),
        "model_tiers_per_task": data.get("model_tiers_per_task"),
        "old_typeName": data.get("typeName"),
    }
    data["name"] = new_name
    if data.get("typeName") in TYPE_NAME_MAP:
        data["typeName"] = TYPE_NAME_MAP[data["typeName"]]
    if "required_skills" in data:
        data["required_skills"] = [
            re.sub(
                rf"(~/\.gemini/agents/|/\.gemini/agents/){re.escape(old_name)}\b",
                rf"\g<1>{new_name}",
                s,
            )
            for s in data["required_skills"]
        ]
    snapshot["new_typeName"] = data.get("typeName")
    new_text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if not dry_run and new_text != path.read_text(encoding="utf-8"):
        path.write_text(new_text, encoding="utf-8")
    return snapshot


def update_file(path: Path, dry_run: bool) -> bool:
    """Rewrite a markdown/text file in place if changed."""
    if not path.exists():
        return False
    orig = path.read_text(encoding="utf-8")
    new = rewrite_text(orig)
    if new != orig:
        if not dry_run:
            path.write_text(new, encoding="utf-8")
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Rename specialist agent dirs and references.")
    parser.add_argument("--dry-run", action="store_true", help="Report planned changes without writing.")
    parser.add_argument("--no-sync", action="store_true", help="Skip running gemini-sync.")
    parser.add_argument(
        "--gemini-dir",
        type=Path,
        default=Path.home() / ".gemini",
        help="Path to ~/.gemini directory.",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to protein-design repo.",
    )
    args = parser.parse_args()

    agents_dir = args.gemini_dir / "agents"
    report: dict = {"renamed_dirs": [], "missing_dirs": [], "settings": [], "updated_files": []}

    # Step 1: Rename agent directories and update files inside each.
    for old, new in RENAME_MAP.items():
        old_dir = agents_dir / old
        new_dir = agents_dir / new
        if old_dir.exists() and not new_dir.exists():
            if not args.dry_run:
                shutil.move(str(old_dir), str(new_dir))
            report["renamed_dirs"].append(f"{old} -> {new}")
            target_dir = old_dir if args.dry_run else new_dir
        elif new_dir.exists():
            report["renamed_dirs"].append(f"{new} (already renamed)")
            target_dir = new_dir
        else:
            report["missing_dirs"].append(f"{old} -> {new} (not present)")
            continue

        settings_path = target_dir / "settings.json"
        if settings_path.exists():
            report["settings"].append(update_settings_json(settings_path, old, new, args.dry_run))

        for md_name in ("AGENT.md", "memory.md"):
            md_path = target_dir / md_name
            if update_file(md_path, args.dry_run):
                report["updated_files"].append(str(agents_dir / new / md_name))

    # Step 2: Update ~/.gemini/GEMINI.md and skill references to ~/.gemini/agents/<new>/
    for gfile in (
        args.gemini_dir / "GEMINI.md",
        args.gemini_dir / "skills" / "colab-secretary" / "SKILL.md",
        args.gemini_dir / "skills" / "imessage-notify" / "SKILL.md",
    ):
        if update_file(gfile, args.dry_run):
            report["updated_files"].append(str(gfile))

    # Step 3: Update AGENTS.md and CLAUDE.md in repo (never touch docs/HANDOFF.md).
    for rfile in (args.repo_dir / "AGENTS.md", args.repo_dir / "CLAUDE.md"):
        if update_file(rfile, args.dry_run):
            report["updated_files"].append(str(rfile))

    # Step 4: Run gemini-sync if requested.
    if not args.dry_run and not args.no_sync:
        sync_bin = shutil.which("gemini-sync") or str(Path.home() / ".local" / "bin" / "gemini-sync")
        proc = subprocess.run([sync_bin], check=True, capture_output=True, text=True)
        report["gemini_sync_returncode"] = proc.returncode
        report["gemini_sync_output"] = (proc.stdout + proc.stderr).strip()

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
