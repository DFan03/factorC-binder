#!/usr/bin/env python3
"""Check the project's long-term memory across the global + project-local split.

After the 2026-12-16 split, target-agnostic lessons live in:
  ~/.gemini/skills/binder-design/references/{incident_ledger,anti_patterns}.md
and Factor C project-specific lessons live in:
  .agents/skills/factorc-design-lessons/references/{incident_ledger,anti_patterns}.md

This checker verifies the UNION of global + project-local ledgers and
anti-pattern lookup files for:
  1. ORPHAN CITATION  - a rule/anti-pattern cites an ID with NO ledger row.
  2. UNINDEXED LESSON - a ledger row appears in NO anti_patterns.md file.
  3. STALE COUNT      - advertised incident count disagrees with union total.

Exit code 0 = clean, 1 = findings. Nothing is invented or fabricated.

Usage:
    python3 scripts/check_memory_integrity.py
    python3 scripts/check_memory_integrity.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GLOBAL_REFS = Path.home() / ".gemini" / "skills" / "binder-design" / "references"
LOCAL_REFS = REPO / ".agents" / "skills" / "factorc-design-lessons" / "references"

LEDGERS = [GLOBAL_REFS / "incident_ledger.md", LOCAL_REFS / "incident_ledger.md"]
ANTIS = [GLOBAL_REFS / "anti_patterns.md", LOCAL_REFS / "anti_patterns.md"]

RULE_FILES = [
    REPO / "AGENTS.md",
    REPO / "CLAUDE.md",
    REPO / "docs" / "HANDOFF.md",
    Path.home() / ".gemini" / "GEMINI.md",
]

ID_RE = r"(?:S1|S2|W1[0-9]|GOV)-[0-9]+"
LEDGER_ROW_RE = re.compile(rf"^\|\s*`({ID_RE})`", re.M)
ANY_ID_RE = re.compile(rf"`({ID_RE})`")


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def claimed_count(text: str) -> int | None:
    m = re.search(r"\*\*(\d+)\*\*\s+(?:historical\s+)?(?:biophysical\s+)?(?:traps|incidents)", text)
    if m:
        return int(m.group(1))
    m = re.search(r"`(\d+)`\s+Incidents", text)
    return int(m.group(1)) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    findings: list[dict] = []
    ledger_ids: set[str] = set()
    anti_ids: set[str] = set()

    for lp in LEDGERS:
        txt = read(lp)
        if not txt:
            findings.append({"kind": "missing_file", "file": str(lp), "detail": f"cannot read {lp}"})
            continue
        ledger_ids |= set(LEDGER_ROW_RE.findall(txt))

    for apath in ANTIS:
        txt = read(apath)
        if not txt:
            findings.append({"kind": "missing_file", "file": str(apath), "detail": f"cannot read {apath}"})
            continue
        anti_ids |= set(ANY_ID_RE.findall(txt))

    actual_total = len(ledger_ids)

    if ledger_ids and anti_ids:
        for lost in sorted(ledger_ids - anti_ids):
            findings.append({
                "kind": "unindexed_lesson",
                "id": lost,
                "detail": f"{lost} has a ledger row but appears in neither global nor local anti_patterns.md",
            })
        for ghost in sorted(anti_ids - ledger_ids):
            findings.append({
                "kind": "orphan_citation",
                "id": ghost,
                "detail": f"{ghost} is cited in anti_patterns.md but has NO ledger row in global or local incident_ledger.md",
            })

        # Advertised counts in split headers refer to the combined union ledger total.
        for path in (*LEDGERS, *ANTIS):
            txt = read(path)
            claim = claimed_count(txt)
            if claim is not None and claim != actual_total:
                findings.append({
                    "kind": "stale_count",
                    "file": str(path),
                    "detail": f"{path.name} advertises {claim} incidents; union ledger actual = {actual_total}",
                })

    for rf in RULE_FILES:
        txt = read(rf)
        if not txt:
            continue
        for cited in sorted(set(ANY_ID_RE.findall(txt)) - ledger_ids):
            findings.append({
                "kind": "orphan_citation",
                "id": cited,
                "file": str(rf),
                "detail": f"{rf.name} cites {cited} as a rule but no ledger row defines it",
            })

    if args.json:
        print(json.dumps({
            "findings": findings,
            "ledger_ids": actual_total,
            "indexed_ids": len(anti_ids),
        }, indent=2))
        return 1 if findings else 0

    print(f"Memory integrity: {actual_total} union ledger lessons (global+local), {len(anti_ids)} indexed IDs")
    if not findings:
        print("CLEAN - every lesson is indexed, every cited ID is defined, and union counts agree.")
        return 0

    by_kind: dict[str, list[dict]] = {}
    for f in findings:
        by_kind.setdefault(f["kind"], []).append(f)
    for kind, items in by_kind.items():
        print(f"\n{kind.upper()} ({len(items)}):")
        for f in items:
            print(f"  - {f['detail']}")
    print(f"\n{len(findings)} finding(s). Filling a missing ledger row is a scientific act: hand it to the PI or Scientist, never auto-generate it.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
